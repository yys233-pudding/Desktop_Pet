import os
import pty
import threading

import pytest

from motion import motor_serial


@pytest.mark.parametrize(
    ("direction", "duration", "speed", "expected"),
    (
        ("forward", 1.0, 0.5, b"MOVE forward 128 1000\n"),
        ("backward", 0.01, -1, b"MOVE backward 0 100\n"),
        ("left", 99, 2, b"MOVE left 255 30000\n"),
        ("right", 0.25, 0.25, b"MOVE right 64 250\n"),
    ),
)
def test_build_move_command(direction, duration, speed, expected):
    assert motor_serial.build_move_command(direction, duration, speed) == expected


def test_build_move_command_rejects_unknown_direction():
    with pytest.raises(ValueError, match="unsupported direction"):
        motor_serial.build_move_command("up", 1, 0.5)


def test_build_stop_command():
    assert motor_serial.build_stop_command() == b"STOP 0\n"
    assert motor_serial.build_stop_command(emergency=True) == b"STOP 1\n"


def test_find_serial_port_prefers_explicit_path(tmp_path):
    device = tmp_path / "esp32"
    device.touch()
    assert motor_serial.find_serial_port(str(device)) == str(device)


def test_find_serial_port_reports_missing_explicit_path(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(motor_serial.MotorSerialError, match="not found"):
        motor_serial.find_serial_port(str(missing))


def test_controller_exchanges_command_and_ignores_async_lines():
    master_fd, slave_fd = pty.openpty()
    slave_path = os.ttyname(slave_fd)
    received = []

    def esp32_firmware():
        received.append(os.read(master_fd, 256))
        os.write(master_fd, b"EVENT STOP timeout\nOK MOVE forward 128 1000\n")

    worker = threading.Thread(target=esp32_firmware, daemon=True)
    worker.start()
    controller = motor_serial.MotorSerialController(
        port=slave_path,
        ack_timeout=1.0,
        startup_delay=0,
    )
    try:
        reply = controller.move("forward", 1.0, 0.5)
    finally:
        controller.close()
        os.close(slave_fd)
        os.close(master_fd)
    worker.join(timeout=1)

    assert received == [b"MOVE forward 128 1000\n"]
    assert reply == "OK MOVE forward 128 1000"


def test_controller_surfaces_firmware_rejection():
    master_fd, slave_fd = pty.openpty()
    slave_path = os.ttyname(slave_fd)

    def esp32_firmware():
        os.read(master_fd, 256)
        os.write(master_fd, b"ERR invalid_move\n")

    worker = threading.Thread(target=esp32_firmware, daemon=True)
    worker.start()
    controller = motor_serial.MotorSerialController(
        port=slave_path,
        ack_timeout=1.0,
        startup_delay=0,
    )
    try:
        with pytest.raises(motor_serial.MotorCommandRejected, match="invalid_move"):
            controller.move("left", 1.0, 0.5)
    finally:
        controller.close()
        os.close(slave_fd)
        os.close(master_fd)
    worker.join(timeout=1)
