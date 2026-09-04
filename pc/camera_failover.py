"""Deterministic dual-camera failover arbiter (no LLM involved).

The desktop pet has two camera sources:

- ``pc_camera`` — the camera attached to the PC (preferred / home state)
- ``pi_camera``  — the USB camera on the Raspberry Pi (search fallback)

Exactly one camera runs at any time. Both detectors poll
``GET /vision/active`` and sleep while their source is not active, so the
arbiter's ``active_source`` is the single switch that decides who works.

State machine (timers in seconds):

    PC_CAM (default, preferred)
      t = seconds since the PC camera last saw a face
      face seen                  -> t := 0, stay
      t >= pc_no_face_seconds    -> switch to PI_CAM, t := 0

    PI_CAM (search state)
      t = dwell time since entering this state (face does NOT reset it)
      t >= pi_max_dwell_seconds                -> back to PC_CAM (probe), t := 0
      no face AND t >= pi_give_up_seconds      -> back to PC_CAM early, t := 0
      (face seen AND t < pi_max_dwell)         -> stay

A second, independent timer ``t_absent`` counts seconds since EITHER camera
last saw a face and is only reset by an actual detection — never by a state
switch. It feeds the LLM's proactive-engagement feature (console "activity"
setting); the FSM's own ``t`` would never grow past the dwell time because
every switch resets it.

All parameters come from the console settings (``camera_failover`` block) so
they are hot-reloadable from the web UI. This module is deliberately free of
I/O and of imports from the rest of the project, so it stays unit-testable.
"""

from __future__ import annotations

PC_CAMERA = "pc_camera"
PI_CAMERA = "pi_camera"

DEFAULT_CONFIG: dict = {
    "enabled": True,
    "pc_no_face_seconds": 5.0,
    "pi_max_dwell_seconds": 30.0,
    "pi_give_up_seconds": 5.0,
}

# Bounds mirror the server-side settings validator (pc/console_state.py).
_BOUNDS = {
    "pc_no_face_seconds": (1.0, 60.0),
    "pi_max_dwell_seconds": (5.0, 600.0),
    "pi_give_up_seconds": (1.0, 120.0),
}


def _normalize_config(cfg: dict | None) -> dict:
    out = dict(DEFAULT_CONFIG)
    if isinstance(cfg, dict):
        out["enabled"] = bool(cfg.get("enabled", out["enabled"]))
        for key, (low, high) in _BOUNDS.items():
            try:
                value = float(cfg.get(key, out[key]))
            except (TypeError, ValueError):
                continue
            out[key] = max(low, min(value, high))
    return out


class CameraFailover:
    """Hysteresis state machine deciding which camera source is trusted."""

    def __init__(self, now: float = 0.0):
        self.active_source: str = PC_CAMERA
        self.state_entered_at: float = now
        # PC-state timer anchor: last time the PC camera saw a face.
        # Reset on every entry into PC state (the drawing's "t := 0"), giving
        # the PC camera a fresh pc_no_face_seconds probe window each time.
        self.pc_last_face_at: float = now
        # t_absent anchor: last time EITHER camera saw a face. Only a real
        # detection resets it — switching cameras does not.
        self.last_face_seen_at: float | None = None
        self._born_at: float = now
        # Last /vision/upload arrival per source (used to detect a dead Pi).
        self.last_upload_at: dict[str, float] = {}
        self.switch_count: int = 0
        self.last_switch_at: float | None = None
        self.last_switch_reason: str | None = None

    # ── Timers ──────────────────────────────────────────────────────────────

    def t(self, now: float) -> float:
        """The FSM's internal timer (meaning depends on the active state)."""
        if self.active_source == PC_CAMERA:
            return max(0.0, now - self.pc_last_face_at)
        return max(0.0, now - self.state_entered_at)

    def t_absent(self, now: float) -> float:
        """Seconds since any camera saw a face (never reset by switching)."""
        anchor = self.last_face_seen_at if self.last_face_seen_at is not None else self._born_at
        return max(0.0, now - anchor)

    # ── Events ──────────────────────────────────────────────────────────────

    def observe(
        self,
        source: str,
        face_detected: bool,
        now: float,
        cfg: dict | None = None,
    ) -> bool:
        """Feed one new vision snapshot. Returns True if a switch happened.

        Only snapshots from the *active* source can trigger transitions;
        other sources are still timestamped (liveness) but never trusted.
        """
        config = _normalize_config(cfg)
        self.last_upload_at[source] = now

        if not config["enabled"]:
            self.active_source = PC_CAMERA
            if face_detected and source == PC_CAMERA:
                self.last_face_seen_at = now
            return False

        if face_detected and source == self.active_source:
            self.last_face_seen_at = now

        if source != self.active_source:
            return False
        return self._evaluate(face_detected=face_detected, now=now, config=config)

    def tick(
        self,
        now: float,
        cfg: dict | None = None,
        stale_after: float = 5.0,
    ) -> bool:
        """Time-driven re-evaluation (called from /vision/active polls).

        Keeps the FSM moving when the active source goes silent: a dead Pi
        stops uploading, so no observe() call would ever fire the give-up
        edge. A silent active source counts as "no face".
        """
        config = _normalize_config(cfg)
        if not config["enabled"]:
            self.active_source = PC_CAMERA
            return False

        face_detected = False  # no fresh evidence during a tick
        if self.active_source == PI_CAMERA:
            last_pi = self.last_upload_at.get(PI_CAMERA)
            if last_pi is not None and now - last_pi < stale_after:
                # Pi is alive and reporting; its latest observe() already
                # applied the face/no-face edges. Only the dwell edge is
                # purely time-driven.
                dwell = now - self.state_entered_at
                if dwell >= config["pi_max_dwell_seconds"]:
                    self._switch(PC_CAMERA, "pi_dwell_expired", now)
                    return True
                return False
            # Pi silent: fall through and let the give-up edge fire.
        return self._evaluate(face_detected=face_detected, now=now, config=config)

    # ── Internals ───────────────────────────────────────────────────────────

    def _evaluate(self, face_detected: bool, now: float, config: dict) -> bool:
        if self.active_source == PC_CAMERA:
            if face_detected:
                self.pc_last_face_at = now
                return False
            if now - self.pc_last_face_at >= config["pc_no_face_seconds"]:
                self._switch(PI_CAMERA, "pc_no_face", now)
                return True
            return False

        # PI_CAMERA: t is dwell time; a face on the Pi does NOT reset it.
        dwell = now - self.state_entered_at
        if dwell >= config["pi_max_dwell_seconds"]:
            self._switch(PC_CAMERA, "pi_dwell_expired", now)
            return True
        if not face_detected and dwell >= config["pi_give_up_seconds"]:
            self._switch(PC_CAMERA, "pi_gave_up", now)
            return True
        return False

    def _switch(self, to: str, reason: str, now: float) -> None:
        self.active_source = to
        self.state_entered_at = now
        if to == PC_CAMERA:
            # Probe grace: the PC camera gets a full pc_no_face_seconds window
            # to find the user before the FSM may leave again (t := 0).
            self.pc_last_face_at = now
        self.switch_count += 1
        self.last_switch_at = now
        self.last_switch_reason = reason

    # ── Reporting ───────────────────────────────────────────────────────────

    def status(self, now: float, cfg: dict | None = None) -> dict:
        config = _normalize_config(cfg)

        def _age(source: str) -> float | None:
            ts = self.last_upload_at.get(source)
            return None if ts is None else round(max(0.0, now - ts), 1)

        return {
            "enabled": config["enabled"],
            "active_source": self.active_source,
            "t": round(self.t(now), 1),
            "t_absent_s": round(self.t_absent(now), 1),
            "state_entered_at": self.state_entered_at,
            "dwell_s": round(max(0.0, now - self.state_entered_at), 1),
            "switch_count": self.switch_count,
            "last_switch_at": self.last_switch_at,
            "last_switch_reason": self.last_switch_reason,
            "pc_upload_age_s": _age(PC_CAMERA),
            "pi_upload_age_s": _age(PI_CAMERA),
            "config": config,
        }
