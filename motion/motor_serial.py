"""Persistent Raspberry Pi -> ESP32 USB-serial motor transport.

The web console and LLM tools already terminate at ``pi.server``.  This module
implements the final hop to the ESP32 without adding a third-party dependency:
newline-delimited ASCII commands are written through Linux's native serial
device API and every command must be acknowledged by the firmware.
"""

from __future__ import annotations

import atexit
import glob
import os
import select
import termios
import threading
import time
import tty
from typing import Literal


Direction = Literal["forward", "backward", "left", "right"]
VALID_DIRECTIONS = {"forward", "backward", "left", "right"}

_AUTO_PORT_PATTERNS = (
    "/dev/serial/by-id/*",
    "/dev/ttyUSB*",
    "/dev/ttyACM*",
)


class MotorSerialError(RuntimeError):
    """The ESP32 serial connection or command exchange failed."""


class MotorCommandRejected(MotorSerialError):
    """The ESP32 received a command but rejected it."""


def find_serial_port(explicit_port: str | None = None) -> str:
    """Resolve a configured port, otherwise select the first stable candidate."""
    configured = (explicit_port or os.getenv("ESP32_SERIAL_PORT", "")).strip()
    if configured and configured.lower() != "auto":
        configured = os.path.expanduser(configured)
        if not os.path.exists(configured):
            raise MotorSerialError(f"configured ESP32 serial port not found: {configured}")
        return configured

    for pattern in _AUTO_PORT_PATTERNS:
        candidates = sorted(path for path in glob.glob(pattern) if os.path.exists(path))
        if candidates:
            return candidates[0]
    raise MotorSerialError(
        "ESP32 serial port not found; connect its USB data cable to the Pi "
        "or set ESP32_SERIAL_PORT"
    )


def build_move_command(direction: Direction, duration: float, speed: float) -> bytes:
    """Encode a bounded move as ``MOVE <direction> <pwm> <milliseconds>``."""
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"unsupported direction: {direction}")
    bounded_duration = max(0.1, min(float(duration), 30.0))
    bounded_speed = max(0.0, min(float(speed), 1.0))
    pwm = round(bounded_speed * 255)
    duration_ms = round(bounded_duration * 1000)
    return f"MOVE {direction} {pwm} {duration_ms}\n".encode("ascii")


def build_stop_command(emergency: bool = False) -> bytes:
    """Encode an immediate stop; firmware treats emergency stop as latched-low."""
    return f"STOP {1 if emergency else 0}\n".encode("ascii")


class MotorSerialController:
    """Thread-safe, reconnecting serial connection shared by all HTTP workers."""

    def __init__(
        self,
        port: str | None = None,
        baud_rate: int | None = None,
        ack_timeout: float | None = None,
        startup_delay: float | None = None,
    ):
        self._configured_port = port
        self._baud_rate = int(
            baud_rate if baud_rate is not None else os.getenv("ESP32_BAUD_RATE", "115200")
        )
        self._ack_timeout = max(
            0.05,
            float(
                ack_timeout
                if ack_timeout is not None
                else os.getenv("ESP32_ACK_TIMEOUT_SECONDS", "1.0")
            ),
        )
        self._startup_delay = max(
            0.0,
            float(
                startup_delay
                if startup_delay is not None
                else os.getenv("ESP32_STARTUP_DELAY_SECONDS", "1.2")
            ),
        )
        self._fd: int | None = None
        self._open_port: str | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = None
        self._open_port = None

    def _ensure_open_unlocked(self) -> int:
        port = find_serial_port(self._configured_port)
        if self._fd is not None and self._open_port == port:
            return self._fd

        self._close_unlocked()
        flags = os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK
        flags |= getattr(os, "O_CLOEXEC", 0)
        fd: int | None = None
        try:
            fd = os.open(port, flags)
            self._configure_port(fd)
        except (MotorSerialError, OSError) as exc:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if isinstance(exc, MotorSerialError):
                raise
            raise MotorSerialError(f"cannot open ESP32 serial port {port}: {exc}") from exc

        self._fd = fd
        self._open_port = port
        if self._startup_delay:
            # Some ESP32 USB-UART boards reset when their serial port opens.
            time.sleep(self._startup_delay)
        try:
            termios.tcflush(fd, termios.TCIFLUSH)
        except termios.error:
            pass
        return fd

    def _configure_port(self, fd: int) -> None:
        baud_constant = getattr(termios, f"B{self._baud_rate}", None)
        if baud_constant is None:
            raise MotorSerialError(f"unsupported serial baud rate: {self._baud_rate}")

        tty.setraw(fd, termios.TCSANOW)
        attrs = termios.tcgetattr(fd)
        attrs[2] &= ~(termios.PARENB | termios.CSTOPB | termios.CSIZE)
        attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[4] = baud_constant
        attrs[5] = baud_constant
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attrs)

    @staticmethod
    def _write_all(fd: int, payload: bytes, deadline: float) -> None:
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MotorSerialError("timed out writing command to ESP32")
            _, writable, _ = select.select([], [fd], [], remaining)
            if not writable:
                raise MotorSerialError("timed out writing command to ESP32")
            written = os.write(fd, view)
            view = view[written:]

    @staticmethod
    def _read_reply(fd: int, deadline: float) -> str:
        buffer = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MotorSerialError("ESP32 did not acknowledge the motor command")
            readable, _, _ = select.select([fd], [], [], remaining)
            if not readable:
                raise MotorSerialError("ESP32 did not acknowledge the motor command")
            chunk = os.read(fd, 256)
            if not chunk:
                raise MotorSerialError("ESP32 serial connection closed")
            buffer.extend(chunk)
            while b"\n" in buffer:
                raw_line, _, remainder = buffer.partition(b"\n")
                buffer[:] = remainder
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("OK"):
                    return line
                if line.startswith("ERR"):
                    raise MotorCommandRejected(line)
                # Ignore asynchronous READY/EVENT lines and wait for this ACK.

    def _exchange(self, command: bytes) -> str:
        with self._lock:
            last_error: Exception | None = None
            for attempt in range(2):
                try:
                    fd = self._ensure_open_unlocked()
                    try:
                        termios.tcflush(fd, termios.TCIFLUSH)
                    except termios.error:
                        pass
                    deadline = time.monotonic() + self._ack_timeout
                    self._write_all(fd, command, deadline)
                    return self._read_reply(fd, deadline)
                except MotorCommandRejected:
                    raise
                except (MotorSerialError, OSError) as exc:
                    last_error = exc
                    self._close_unlocked()
                    if attempt == 0:
                        continue
            raise MotorSerialError(str(last_error or "ESP32 serial command failed"))

    def move(self, direction: Direction, duration: float, speed: float) -> str:
        return self._exchange(build_move_command(direction, duration, speed))

    def stop(self, emergency: bool = False) -> str:
        return self._exchange(build_stop_command(emergency))


_controller = MotorSerialController()
atexit.register(_controller.close)


def move(direction: Direction, duration: float, speed: float) -> str:
    return _controller.move(direction, duration, speed)


def stop(emergency: bool = False) -> str:
    return _controller.stop(emergency)
