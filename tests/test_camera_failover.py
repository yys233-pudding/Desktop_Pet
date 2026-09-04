"""Dual-camera failover arbiter tests.

Covers the deterministic FSM from the design sketch (timers in seconds):

    PC_CAM:  face -> t:=0;  t >= pc_no_face_seconds -> PI_CAM, t:=0
    PI_CAM:  t >= pi_max_dwell_seconds            -> PC_CAM, t:=0
             no face AND t >= pi_give_up_seconds  -> PC_CAM, t:=0
             face AND t < pi_max_dwell            -> stay

plus the server integration: per-source slots never overwrite each other,
only the active source feeds the fused state, and GET /vision/active drives
the time-based edges.
"""
import os
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

import time

from fastapi.testclient import TestClient

from comm.auth import get_secret_headers
from pc import server
from pc.camera_failover import CameraFailover, PC_CAMERA, PI_CAMERA

CFG = {
    "enabled": True,
    "pc_no_face_seconds": 5.0,
    "pi_max_dwell_seconds": 30.0,
    "pi_give_up_seconds": 5.0,
}


# ── Pure FSM ────────────────────────────────────────────────────────────────

def test_pc_face_resets_timer_and_stays():
    fo = CameraFailover(now=100.0)
    assert fo.active_source == PC_CAMERA
    assert not fo.observe(PC_CAMERA, False, 104.0, CFG)   # t=4 < 5: still PC
    assert not fo.observe(PC_CAMERA, True, 106.0, CFG)    # face: t := 0
    assert fo.active_source == PC_CAMERA
    assert not fo.observe(PC_CAMERA, False, 110.9, CFG)   # t=4.9 since face
    assert fo.active_source == PC_CAMERA


def test_pc_no_face_for_threshold_switches_to_pi():
    fo = CameraFailover(now=100.0)
    switched = fo.observe(PC_CAMERA, False, 105.0, CFG)   # t=5
    assert switched
    assert fo.active_source == PI_CAMERA
    assert fo.last_switch_reason == "pc_no_face"
    assert fo.state_entered_at == 105.0                   # t := 0 on entry


def test_pi_face_stays_but_does_not_reset_dwell():
    fo = CameraFailover(now=100.0)
    fo.observe(PC_CAMERA, False, 105.0, CFG)              # → PI at t=105
    # Pi sees the user: stays, dwell keeps counting (face does not reset t)
    assert not fo.observe(PI_CAMERA, True, 120.0, CFG)
    assert fo.active_source == PI_CAMERA
    # Dwell expires at t=135 regardless of the face seen at t=120
    assert fo.observe(PI_CAMERA, True, 135.0, CFG)
    assert fo.active_source == PC_CAMERA
    assert fo.last_switch_reason == "pi_dwell_expired"


def test_pi_no_face_gives_up_early():
    fo = CameraFailover(now=100.0)
    fo.observe(PC_CAMERA, False, 105.0, CFG)              # → PI at t=105
    assert not fo.observe(PI_CAMERA, False, 109.9, CFG)   # dwell 4.9 < 5
    assert fo.active_source == PI_CAMERA
    assert fo.observe(PI_CAMERA, False, 110.0, CFG)       # dwell 5: give up
    assert fo.active_source == PC_CAMERA
    assert fo.last_switch_reason == "pi_gave_up"


def test_pc_reentry_gets_fresh_probe_window():
    fo = CameraFailover(now=100.0)
    fo.observe(PC_CAMERA, False, 105.0, CFG)              # → PI
    fo.observe(PI_CAMERA, False, 110.0, CFG)              # → PC (give up)
    # t := 0 on PC re-entry: 4.9s of no face must NOT switch back immediately
    assert not fo.observe(PC_CAMERA, False, 114.9, CFG)
    assert fo.active_source == PC_CAMERA
    assert fo.observe(PC_CAMERA, False, 115.0, CFG)       # full 5s → PI again
    assert fo.active_source == PI_CAMERA


def test_standby_source_never_triggers_transitions():
    fo = CameraFailover(now=100.0)
    # Pi uploads while PC is active: recorded for liveness, never trusted
    assert not fo.observe(PI_CAMERA, True, 130.0, CFG)
    assert fo.active_source == PC_CAMERA
    assert fo.last_upload_at[PI_CAMERA] == 130.0


def test_disabled_failover_stays_on_pc():
    fo = CameraFailover(now=100.0)
    cfg = {**CFG, "enabled": False}
    assert not fo.observe(PC_CAMERA, False, 999.0, cfg)
    assert fo.active_source == PC_CAMERA


def test_tick_moves_fsm_when_active_source_is_silent():
    fo = CameraFailover(now=100.0)
    fo.observe(PC_CAMERA, False, 105.0, CFG)              # → PI at t=105
    # Pi dies: no uploads. tick() must still give up after the dwell floor.
    assert fo.tick(110.0, CFG, stale_after=5.0)
    assert fo.active_source == PC_CAMERA
    assert fo.last_switch_reason == "pi_gave_up"


def test_t_absent_only_resets_on_real_detection():
    fo = CameraFailover(now=100.0)
    fo.observe(PC_CAMERA, True, 102.0, CFG)               # face at t=102
    fo.observe(PC_CAMERA, False, 107.0, CFG)              # → PI (t reset, t_absent not)
    assert fo.t(107.0) == 0.0                             # FSM timer reset
    assert fo.t_absent(107.0) == 5.0                      # absence keeps counting
    fo.observe(PI_CAMERA, True, 120.0, CFG)               # Pi finds the user
    assert fo.t_absent(120.0) == 0.0                      # only now it resets


# ── Server integration ──────────────────────────────────────────────────────

def _vision_payload(source, sequence, face, captured_at=None, emotion="sad") -> dict:
    return {
        "schema_version": 1,
        "source": source,
        "captured_at": time.time() if captured_at is None else captured_at,
        "sequence": sequence,
        "face_detected": face,
        "dominant_emotion": emotion if face else None,
        "confidence": 0.83 if face else 0.0,
        "emotions": {emotion: 83.0} if face else {},
        "observation_window_s": 5.0,
        "detector_status": "ok" if face else "no_face",
    }


def _reset_server(monkeypatch):
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_vision_states", {})
    monkeypatch.setattr(server, "_failover", CameraFailover(time.time()))
    monkeypatch.setattr(server, "LLM_DRY_RUN", True)      # no cloud calls
    monkeypatch.setattr(server, "LLM_PREVIEW_MODE", False)
    monkeypatch.setattr(server, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(server, "_last_signature", None)
    monkeypatch.setattr(server, "_last_decision_at", None)


def test_two_sources_never_overwrite_and_only_active_feeds_fusion(monkeypatch):
    _reset_server(monkeypatch)
    client = TestClient(server.app, headers=get_secret_headers())

    client.post("/vision/upload", json=_vision_payload(PC_CAMERA, 1, True))
    client.post("/vision/upload", json=_vision_payload(PI_CAMERA, 1, True, emotion="happy"))

    # Both slots retained; the active source (PC) is what the fusion sees
    assert set(server._vision_states) == {PC_CAMERA, PI_CAMERA}
    fusion = server._build_fusion_state()
    assert fusion["emotion"]["source"] == PC_CAMERA
    assert fusion["emotion"]["emotion"] == "sad"          # PC value, not Pi's "happy"

    # Force the arbiter onto the Pi: now the Pi slot feeds the fusion
    server._failover._switch(PI_CAMERA, "test", time.time())
    fusion = server._build_fusion_state()
    assert fusion["emotion"]["source"] == PI_CAMERA
    assert fusion["emotion"]["emotion"] == "happy"


def test_vision_active_endpoint_returns_arbiter_status():
    client = TestClient(server.app)
    resp = client.get("/vision/active")                   # GET needs no auth
    assert resp.status_code == 200
    body = resp.json()
    assert body["active_source"] in (PC_CAMERA, PI_CAMERA)
    assert "t" in body and "t_absent_s" in body and "config" in body
    assert body["config"]["pc_no_face_seconds"] >= 1


def test_absence_bucket_changes_signature_after_threshold():
    base = {
        "device": "d", "timestamp": 1.0,
        "emotion": {"source": "pc_camera", "emotion": "neutral", "face_detected": False,
                    "stale": False, "detector_status": "no_face"},
        "robot": {"edge_danger": False, "obstacle_detected": False},
        "usage": {"current_app": "VSCode", "stale": False,
                  "continuous_time": 0.0, "today_total": 0.0},
        "voice": {"user_speaking": False, "last_command": None},
    }
    below = {**base, "presence": {"user_absent_s": 800, "engagement_threshold_s": 900}}
    above = {**base, "presence": {"user_absent_s": 901, "engagement_threshold_s": 900}}
    same_bucket = {**base, "presence": {"user_absent_s": 1000, "engagement_threshold_s": 900}}
    off = {**base, "presence": {"user_absent_s": 99999, "engagement_threshold_s": None}}

    assert server._decision_signature(below) != server._decision_signature(above)
    assert server._decision_signature(above) == server._decision_signature(same_bucket)
    # "off" level: absence never enters the signature
    assert server._decision_signature(off) == server._decision_signature(below)
