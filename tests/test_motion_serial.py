from collections import deque

import pytest

from pi.motion_serial import (
    MotionCommandRejected,
    MotionTransportError,
    SerialMotionBridge,
)


class FakeSerial:
    def __init__(self, lines=()):
        self.lines = deque(lines)
        self.writes = []
        self.closed = False
        self.reset_count = 0

    def write(self, value):
        self.writes.append(value)
        return len(value)

    def flush(self):
        return None

    def readline(self):
        return self.lines.popleft() if self.lines else b""

    def reset_input_buffer(self):
        self.reset_count += 1

    def close(self):
        self.closed = True


def bridge_for(fake, timeout=0.05):
    return SerialMotionBridge(
        "/dev/fake-esp32",
        ack_timeout_s=timeout,
        boot_wait_s=0,
        serial_factory=lambda **_kwargs: fake,
        initial_request_id=1,
    )


def test_move_ignores_boot_text_and_returns_matching_ack():
    fake = FakeSerial([
        b"Desktop Pet ESP32 motion test\n",
        b"OK V1 99 MOVE left 1.000 0.800 -1.000 1\n",
        b"OK V1 1 MOVE forward 2.000 0.800 8.000 0\n",
    ])
    bridge = bridge_for(fake)

    ack = bridge.move("forward", 2, 0.8)

    assert fake.writes == [b"V1 1 MOVE forward 2.000 0.800 0\n"]
    assert ack.request_id == 1
    assert ack.action == "MOVE"
    assert ack.fields == ("forward", "2.000", "0.800", "8.000", "0")
    assert bridge.status()["connected"] is True


def test_connection_is_reused_and_request_ids_increase():
    fake = FakeSerial([
        b"OK V1 1 MOVE left 1.000 0.800 -1.000 1\n",
        b"OK V1 2 STOP 1\n",
    ])
    factory_calls = []

    def factory(**kwargs):
        factory_calls.append(kwargs)
        return fake

    bridge = SerialMotionBridge(
        "/dev/fake-esp32",
        ack_timeout_s=0.05,
        boot_wait_s=0,
        serial_factory=factory,
        initial_request_id=1,
    )

    bridge.move("left", 1, 0.8, 1)
    bridge.stop(True)

    assert len(factory_calls) == 1
    assert fake.writes == [
        b"V1 1 MOVE left 1.000 0.800 1\n",
        b"V1 2 STOP 1\n",
    ]


def test_esp32_error_is_exposed_without_dropping_connection():
    fake = FakeSerial([
        b"ERR V1 1 DIRECTION_BUDGET_EXHAUSTED forward\n",
    ])
    bridge = bridge_for(fake)

    with pytest.raises(MotionCommandRejected) as caught:
        bridge.move("forward", 1, 0.8)

    assert caught.value.code == "direction_budget_exhausted"
    assert bridge.status()["connected"] is True
    assert "DIRECTION_BUDGET_EXHAUSTED" in bridge.status()["last_error"]


def test_ack_timeout_closes_connection_so_next_request_can_reconnect():
    fake = FakeSerial()
    bridge = bridge_for(fake, timeout=0.01)

    with pytest.raises(MotionTransportError, match="ACK timeout"):
        bridge.stop(False)

    assert fake.closed is True
    assert bridge.status()["connected"] is False
    assert fake.writes == [b"V1 1 STOP 0\n", b"V1 1 STOP 0\n"]


def test_lost_ack_retries_same_request_id_without_reopening_port():
    class RetrySerial(FakeSerial):
        def readline(self):
            if len(self.writes) < 2:
                return b""
            if self.lines:
                return self.lines.popleft()
            return b""

    fake = RetrySerial([b"OK V1 1 MOVE forward 1.000 0.800 9.000 0\n"])
    bridge = bridge_for(fake, timeout=0.001)

    ack = bridge.move("forward", 1, 0.8)

    assert ack.action == "MOVE"
    assert fake.writes == [
        b"V1 1 MOVE forward 1.000 0.800 0\n",
        b"V1 1 MOVE forward 1.000 0.800 0\n",
    ]
    assert fake.closed is False


def test_query_status_maps_world_budgets_to_current_heading():
    fake = FakeSerial([
        b"OK V1 1 STATUS 3 1 stop 0.000 1.000 2.000 3.000 4.000\n",
    ])
    bridge = bridge_for(fake)

    status = bridge.query_status()

    assert fake.writes == [b"V1 1 STATUS\n"]
    assert status["heading"] == "boot_left"
    assert status["heading_reliable"] is True
    # After a left turn, the original boot-forward direction is to the
    # robot's right, exactly matching the requested rotating-array behavior.
    assert status["direction_used_seconds"] == {
        "forward": 4.0,
        "right": 1.0,
        "backward": 2.0,
        "left": 3.0,
    }
    assert status["direction_remaining_seconds"]["right"] == 9.0
