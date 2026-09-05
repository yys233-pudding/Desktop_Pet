"""Persistent, ACK-verified USB serial transport for ESP32 motor commands.

The wire protocol is deliberately small and line based::

    V1 <request-id> MOVE <direction> <duration-seconds> <speed> <quarter-turns>
    V1 <request-id> STOP <emergency-0-or-1>
    V1 <request-id> STATUS
    V1 <request-id> BOUNDARY <length-seconds> <width-seconds>

Every request must receive exactly one matching ``OK`` or ``ERR`` line.  The
bridge keeps the port open so normal commands do not repeatedly reset the
ESP32 and a lock prevents concurrent FastAPI requests from interleaving bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import threading
import time
from typing import Any, Callable

try:  # Keep pi.server importable on PCs and CI machines without pyserial.
    import serial  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised through the public error
    serial = None


class MotionTransportError(RuntimeError):
    """The Pi could not open the ESP32 port or verify an acknowledgement."""


class MotionCommandRejected(MotionTransportError):
    """The ESP32 understood a command but refused to execute it."""

    def __init__(self, code: str, raw: str) -> None:
        super().__init__(raw)
        self.code = code.lower()
        self.raw = raw


class MotionAckTimeout(MotionTransportError):
    """No matching ACK arrived before the configured deadline."""


@dataclass(frozen=True)
class SerialAck:
    request_id: int
    action: str
    fields: tuple[str, ...]
    raw: str


class SerialMotionBridge:
    """One serialized, persistent connection to the ESP32 motion controller."""

    PROTOCOL = "V1"
    DIRECTIONS = {"forward", "backward", "left", "right"}

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        ack_timeout_s: float = 1.0,
        boot_wait_s: float = 2.0,
        serial_factory: Callable[..., Any] | None = None,
        initial_request_id: int | None = None,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.ack_timeout_s = max(0.05, ack_timeout_s)
        self.boot_wait_s = max(0.0, boot_wait_s)
        self._serial_factory = serial_factory
        self._connection: Any | None = None
        self._lock = threading.RLock()
        # Avoid colliding with the firmware's one-entry idempotency cache when
        # the Pi process restarts while the ESP32 remains powered.
        generated_id = (time.time_ns() // 1_000_000) % 2_000_000_000
        self._next_request_id = max(1, int(
            generated_id if initial_request_id is None else initial_request_id
        ))
        self._last_ack: str | None = None
        self._last_error: str | None = None

    @classmethod
    def from_env(cls) -> "SerialMotionBridge":
        return cls(
            port=os.getenv(
                "ESP32_SERIAL_PORT",
                "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0",
            ).strip(),
            baudrate=int(os.getenv("ESP32_SERIAL_BAUD", "115200")),
            ack_timeout_s=float(os.getenv("ESP32_ACK_TIMEOUT_SECONDS", "1.0")),
            boot_wait_s=float(os.getenv("ESP32_BOOT_WAIT_SECONDS", "2.0")),
        )

    def _factory(self) -> Callable[..., Any]:
        if self._serial_factory is not None:
            return self._serial_factory
        if serial is None:
            raise MotionTransportError(
                "pyserial is not installed; install pi/requirements.txt on the Raspberry Pi"
            )
        return serial.Serial

    def _disconnect_locked(self, error: str | None = None) -> None:
        connection, self._connection = self._connection, None
        if error:
            self._last_error = error
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._disconnect_locked()

    def _connect_locked(self) -> None:
        if self._connection is not None:
            return
        if not self.port:
            raise MotionTransportError("ESP32_SERIAL_PORT is empty")
        try:
            self._connection = self._factory()(
                port=self.port,
                baudrate=self.baudrate,
                timeout=min(0.1, self.ack_timeout_s),
                write_timeout=self.ack_timeout_s,
            )
            # CH340/CP210x boards commonly reset when the port is first opened.
            if self.boot_wait_s:
                time.sleep(self.boot_wait_s)
            reset_input = getattr(self._connection, "reset_input_buffer", None)
            if callable(reset_input):
                reset_input()
            self._last_error = None
        except Exception as exc:
            message = f"cannot open ESP32 serial port {self.port}: {exc}"
            self._disconnect_locked(message)
            raise MotionTransportError(message) from exc

    def _new_request_id_locked(self) -> int:
        request_id = self._next_request_id
        self._next_request_id = 1 if request_id >= 2_000_000_000 else request_id + 1
        return request_id

    @staticmethod
    def _decode_line(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip()
        return str(value).strip()

    def _write_and_wait_locked(self, request_id: int, command: str) -> SerialAck:
        if self._connection is None:
            raise MotionTransportError("serial port is not open")

        try:
            self._connection.write((command + "\n").encode("ascii"))
            self._connection.flush()
        except Exception as exc:
            message = f"serial write failed: {exc}"
            self._disconnect_locked(message)
            raise MotionTransportError(message) from exc

        deadline = time.monotonic() + self.ack_timeout_s
        while time.monotonic() < deadline:
            try:
                line = self._decode_line(self._connection.readline())
            except Exception as exc:
                message = f"serial read failed: {exc}"
                self._disconnect_locked(message)
                raise MotionTransportError(message) from exc
            if not line:
                continue

            parts = line.split()
            if len(parts) < 4 or parts[0] not in {"OK", "ERR"}:
                continue  # Ignore boot messages and human-readable diagnostics.
            if parts[1] != self.PROTOCOL:
                continue
            try:
                response_id = int(parts[2])
            except ValueError:
                continue
            if response_id != request_id:
                continue  # A delayed response for an older request.

            if parts[0] == "ERR":
                self._last_error = line
                raise MotionCommandRejected(parts[3], line)

            ack = SerialAck(request_id, parts[3], tuple(parts[4:]), line)
            self._last_ack = line
            self._last_error = None
            return ack

        message = f"ESP32 ACK timeout after {self.ack_timeout_s:.2f}s"
        self._last_error = message
        raise MotionAckTimeout(message)

    def _send(self, action: str, arguments: str) -> SerialAck:
        with self._lock:
            self._connect_locked()
            request_id = self._new_request_id_locked()
            command = f"{self.PROTOCOL} {request_id} {action} {arguments}".strip()
            # Retry once on the same open connection with the same request ID.
            # Updated firmware replays its cached ACK without executing twice.
            for attempt in range(2):
                try:
                    return self._write_and_wait_locked(request_id, command)
                except MotionAckTimeout:
                    if attempt == 0:
                        continue
                    self._disconnect_locked(self._last_error)
                    raise
            raise MotionAckTimeout("unreachable")  # pragma: no cover

    def move(
        self, direction: str, duration: float, speed: float,
        quarter_turns: int = 0,
    ) -> SerialAck:
        direction = str(direction).strip().lower()
        if direction not in self.DIRECTIONS:
            raise ValueError(f"invalid direction: {direction}")
        duration = float(duration)
        speed = float(speed)
        if not math.isfinite(duration) or not math.isfinite(speed):
            raise ValueError("duration and speed must be finite")
        duration = max(0.1, min(duration, 30.0))
        speed = max(0.0, min(speed, 1.0))
        quarter_turns = int(quarter_turns)
        if direction in {"forward", "backward"} and quarter_turns != 0:
            raise ValueError("quarter_turns must be 0 for translation")
        if direction in {"left", "right"} and quarter_turns not in {0, 1, 2, 4}:
            raise ValueError("quarter_turns must be 0, 1, 2, or 4 for rotation")
        return self._send(
            "MOVE",
            f"{direction} {duration:.3f} {speed:.3f} {quarter_turns}",
        )

    def stop(self, emergency: bool = False) -> SerialAck:
        return self._send("STOP", "1" if emergency else "0")

    def set_boundary(
        self, length_seconds: float, width_seconds: float | None = None,
    ) -> SerialAck:
        """Set and persist the simulated desk's two half-dimensions."""
        length_seconds = float(length_seconds)
        width_seconds = (
            length_seconds if width_seconds is None else float(width_seconds)
        )
        if (
            not math.isfinite(length_seconds)
            or not math.isfinite(width_seconds)
            or not 1.0 <= length_seconds <= 3600.0
            or not 1.0 <= width_seconds <= 3600.0
        ):
            raise ValueError("boundary length and width must be between 1 and 3600")
        return self._send(
            "BOUNDARY", f"{length_seconds:.3f} {width_seconds:.3f}"
        )

    def query_status(self) -> dict[str, Any]:
        """Read heading, simulated position and body-relative edge distances."""
        ack = self._send("STATUS", "")
        if len(ack.fields) != 8:
            raise MotionTransportError(f"malformed STATUS ACK: {ack.raw}")
        try:
            heading = int(ack.fields[0]) % 4
            reliable = bool(int(ack.fields[1]))
            active_motion = ack.fields[2]
            speed = float(ack.fields[3])
            length_boundary = float(ack.fields[4])
            width_boundary = float(ack.fields[5])
            forward_position = float(ack.fields[6])
            right_position = float(ack.fields[7])
        except ValueError as exc:
            raise MotionTransportError(f"malformed STATUS ACK: {ack.raw}") from exc

        world_names = ("boot_forward", "boot_right", "boot_backward", "boot_left")
        world_projection = (
            forward_position,
            right_position,
            -forward_position,
            -right_position,
        )
        relative_offsets = {
            "forward": 0,
            "right": 1,
            "backward": 2,
            "left": 3,
        }
        relative_position = {
            name: world_projection[(heading + offset) % 4]
            for name, offset in relative_offsets.items()
        }
        return {
            "heading": world_names[heading],
            "heading_quarter_turns_clockwise": heading,
            "heading_reliable": reliable,
            "active_motion": active_motion,
            "speed": speed,
            "boundary_seconds": {
                "length": length_boundary,
                "width": width_boundary,
            },
            "world_position_seconds": {
                "boot_forward_axis": forward_position,
                "boot_right_axis": right_position,
            },
            "world_direction_position_seconds": dict(
                zip(world_names, world_projection)
            ),
            "direction_position_seconds": relative_position,
            "direction_remaining_seconds": {
                name: max(
                    0.0,
                    (
                        length_boundary
                        if (heading + offset) % 2 == 0
                        else width_boundary
                    ) - relative_position[name],
                )
                for name, offset in relative_offsets.items()
            },
            "esp32_ack": ack.raw,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "transport": "usb_serial",
                "port": self.port,
                "baudrate": self.baudrate,
                "protocol": self.PROTOCOL,
                "connected": self._connection is not None,
                "last_ack": self._last_ack,
                "last_error": self._last_error,
            }
