"""In-memory desk-edge simulator for the no-hardware recording branch.

The public payload intentionally mirrors the Pi's ``/motion/status`` response,
so the web console exercises its normal API path even when no Pi or ESP32 is
available. Distances remain seconds internally to preserve that contract;
the browser presents them as centimetres at 3 cm per second.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable


class DeskEdgeReached(ValueError):
    """A move was shortened at the boundary and should be reported as 409."""

    def __init__(self, message: str, motion: dict):
        super().__init__(message)
        self.motion = motion


class DeskEdgeDemo:
    def __init__(
        self,
        length_seconds: float = 100.0,
        width_seconds: float = 100.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._lock = threading.RLock()
        self._clock = clock
        self._length = float(length_seconds)
        self._width = float(width_seconds)
        self._forward = 0.0
        self._right = 0.0
        self._active: dict | None = None

    def reset(self, length_seconds: float = 100.0, width_seconds: float = 100.0) -> None:
        with self._lock:
            self._length = float(length_seconds)
            self._width = float(width_seconds)
            self._forward = 0.0
            self._right = 0.0
            self._active = None

    def configure(self, length_seconds: float, width_seconds: float) -> dict:
        length = float(length_seconds)
        width = float(width_seconds)
        if (
            not math.isfinite(length)
            or not math.isfinite(width)
            or not 1.0 <= length <= 3600.0
            or not 1.0 <= width <= 3600.0
        ):
            raise ValueError("boundary length and width must be between 1 and 3600 seconds")
        with self._lock:
            self._settle_locked()
            self._active = None
            self._length = length
            self._width = width
            self._forward = max(-length, min(self._forward, length))
            self._right = max(-width, min(self._right, width))
            return {
                "status": "success",
                "action": "configure_motion_boundary",
                "demo_mode": True,
                "length_seconds": length,
                "width_seconds": width,
            }

    def move(self, direction: str, duration: float, speed: float) -> dict:
        duration = float(duration)
        speed = float(speed)
        if direction not in {"forward", "backward", "left", "right"}:
            raise ValueError("invalid direction")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive")

        forward_delta = {
            "forward": duration,
            "backward": -duration,
            "left": 0.0,
            "right": 0.0,
        }[direction]
        right_delta = {
            "forward": 0.0,
            "backward": 0.0,
            "left": -duration,
            "right": duration,
        }[direction]

        with self._lock:
            self._settle_locked()
            remaining = self._remaining_locked()[direction]
            effective_duration = min(duration, remaining)
            was_clipped = effective_duration + 1e-9 < duration
            distance_scale = effective_duration / duration
            new_forward = self._forward + forward_delta * distance_scale
            new_right = self._right + right_delta * distance_scale
            started_at = self._clock()
            if effective_duration > 0:
                self._active = {
                    "started_at": started_at,
                    "ends_at": started_at + effective_duration,
                    "start_forward": self._forward,
                    "start_right": self._right,
                    "target_forward": new_forward,
                    "target_right": new_right,
                    "direction": direction,
                }
            result = {
                "status": "success",
                "action": "move",
                "demo_mode": True,
                "direction": direction,
                "duration": effective_duration,
                "requested_duration": duration,
                "speed": speed,
                "distance_cm": effective_duration * 3.0,
                "remaining_after_move_seconds": self._remaining_at(
                    new_forward, new_right
                )[direction],
                "clipped_by_boundary": was_clipped,
            }
            if was_clipped:
                raise DeskEdgeReached(
                    f"simulated desk edge: requested {duration * 3.0:.1f} cm, "
                    f"moving the remaining {effective_duration * 3.0:.1f} cm "
                    f"toward {direction} and stopping at the boundary",
                    result,
                )
            return result

    def stop(self, emergency: bool = False) -> dict:
        with self._lock:
            self._settle_locked()
            self._active = None
            return {
                "status": "success",
                "action": "stop",
                "demo_mode": True,
                "emergency": bool(emergency),
            }

    def _settle_locked(self) -> None:
        if self._active is None:
            return
        active = self._active
        duration = active["ends_at"] - active["started_at"]
        progress = min(1.0, max(0.0, (self._clock() - active["started_at"]) / duration))
        self._forward = active["start_forward"] + (
            active["target_forward"] - active["start_forward"]
        ) * progress
        self._right = active["start_right"] + (
            active["target_right"] - active["start_right"]
        ) * progress
        if progress >= 1.0:
            self._active = None

    def _remaining_at(self, forward: float, right: float) -> dict[str, float]:
        return {
            "forward": max(0.0, self._length - forward),
            "right": max(0.0, self._width - right),
            "backward": max(0.0, self._length + forward),
            "left": max(0.0, self._width + right),
        }

    def _remaining_locked(self) -> dict[str, float]:
        return self._remaining_at(self._forward, self._right)

    def status(self) -> dict:
        with self._lock:
            self._settle_locked()
            return {
                "status": "ok",
                "action": "motion_status",
                "demo_mode": True,
                "hardware": {
                    "transport": "pc_desk_edge_demo",
                    "connected": True,
                    "active_motion": (
                        "stop" if self._active is None else self._active["direction"]
                    ),
                    "boundary_seconds": {
                        "length": self._length,
                        "width": self._width,
                    },
                    "world_position_seconds": {
                        "boot_forward_axis": self._forward,
                        "boot_right_axis": self._right,
                    },
                    "direction_remaining_seconds": self._remaining_locked(),
                },
            }
