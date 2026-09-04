"""
scripts/demo_failover.py
========================
Camera-free end-to-end demo of the dual-camera failover arbiter.

Runs the real FastAPI server in-process (TestClient), shortens the failover
thresholds through the SAME settings API the console sliders use, then plays a
scripted timeline of fake /vision/upload snapshots from both cameras and prints
what the arbiter decides at each step — this is exactly the log/JSON shape you
should expect when testing with real hardware, only faster.

Run from the repository root:
    python scripts/demo_failover.py

No camera, no Pi, no LLM key needed (LLM runs in dry-run mode). Console
runtime files are redirected to a temp dir, so data/ is not touched.
"""

import copy
import os
import sys
import tempfile
import time

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ["LLM_DRY_RUN"] = "true"          # no cloud calls
os.environ["LLM_PREVIEW_MODE"] = "false"
os.environ["LLM_MIN_INTERVAL_SECONDS"] = "0"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Redirect console runtime files so the demo never writes into data/
_tmp = tempfile.mkdtemp(prefix="failover_demo_")
from pc import console_state as cs  # noqa: E402

cs.SETTINGS_FILE = os.path.join(_tmp, "settings.json")
cs.DECISIONS_FILE = os.path.join(_tmp, "decisions.jsonl")
cs.EMOTION_FILE = os.path.join(_tmp, "emotion_history.jsonl")
cs.USAGE_FILE = os.path.join(_tmp, "usage_history.jsonl")
with cs._lock:
    cs._settings.clear()
    cs._settings.update(copy.deepcopy(cs.DEFAULT_SETTINGS))

from fastapi.testclient import TestClient  # noqa: E402

from comm.auth import get_secret_headers  # noqa: E402
from pc import server  # noqa: E402
from pc.camera_failover import CameraFailover  # noqa: E402

# Fresh arbiter + empty per-source slots (module state survives between runs)
server._failover = CameraFailover(time.time())
server._vision_states = {}

client = TestClient(server.app, headers=get_secret_headers())

# ── Shorten thresholds via the console settings API (same call the web page
# sliders make) so the whole demo takes ~15 s instead of ~45 s ──────────────
DEMO_CFG = {"enabled": True, "pc_no_face_seconds": 1,
            "pi_max_dwell_seconds": 4, "pi_give_up_seconds": 1}
r = client.post("/app/settings", json={"camera_failover": DEMO_CFG})
assert r.status_code == 200, r.text
print("⚙️  Demo thresholds applied via POST /app/settings:",
      r.json()["settings"]["camera_failover"])

PASS = True


def check(label, cond, detail=""):
    global PASS
    mark = "✅" if cond else "❌"
    if not cond:
        PASS = False
    print(f"  {mark} {label}" + (f"  ({detail})" if detail else ""))


def snap(source, seq, face, emotion="happy"):
    return {
        "schema_version": 1, "source": source, "captured_at": time.time(),
        "sequence": seq, "face_detected": face,
        "dominant_emotion": emotion if face else None,
        "confidence": 0.9 if face else 0.0,
        "emotions": {emotion: 90.0} if face else {},
        "observation_window_s": 5.0,
        "detector_status": "ok" if face else "no_face",
    }


def upload(source, seq, face):
    r = client.post("/vision/upload", json=snap(source, seq, face))
    assert r.status_code == 200, r.text
    return r.json()


def arbiter():
    return client.get("/vision/active").json()


def show(step, st=None):
    st = st or arbiter()
    print(f"  [{step}] active={st['active_source']:<10} t={st['t']:>4}s "
          f"t_absent={st['t_absent_s']:>4}s  switches={st['switch_count']}"
          + (f"  reason={st['last_switch_reason']}" if st["last_switch_reason"] else ""))
    return st


def wait_switch(to_source, feed_source, feed_face, seq, timeout=6.0, step=0.4):
    """Keep uploading snapshots like a real camera until the arbiter switches.

    Returns (status_dict, switched: bool). Uploads every `step` seconds, which
    mirrors the 1 s / 2 s cadence of the real PC / Pi workers.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        upload(feed_source, seq, feed_face)
        seq += 1
        st = arbiter()
        if st["active_source"] == to_source:
            return st, True, seq
        time.sleep(step)
    return arbiter(), False, seq


print("\n── Step 1: user sits at the PC, PC camera sees a face ──────────────")
upload("pc_camera", 1, face=True)
st = show("t+0s")
check("stays on PC camera", st["active_source"] == "pc_camera")
check("t_absent reset by the face", st["t_absent_s"] < 2)

print("\n── Step 2: user walks away; PC sees nobody (polls every ~0.7s) ─────")
for i in range(2, 5):
    upload("pc_camera", i, face=False)
    show(f"t+{(i-1)*0.7:.1f}s")
    time.sleep(0.7)
st = arbiter()
check("switched to PI after pc_no_face_seconds=2", st["active_source"] == "pi_camera",
      f"reason={st['last_switch_reason']}")

print("\n── Step 3: standby-source uploads are stored but never trusted ─────")
upload("pc_camera", 5, face=True)   # PC camera is 'off'; a stale upload arrives
st = show("standby pc upload")
check("still on PI (no overwrite, no switch)", st["active_source"] == "pi_camera")

print("\n── Step 4: Pi searches, sees nobody → gives up after 2s, back to PC ─")
for i in range(1, 4):
    upload("pi_camera", i, face=False)
    show(f"pi t+{i*0.7:.1f}s")
    time.sleep(0.7)
st = arbiter()
check("gave up and returned to PC", st["active_source"] == "pc_camera",
      f"reason={st['last_switch_reason']}")

print("\n── Step 5: PC still empty for 2s → Pi again; this time Pi finds user ─")
for i in range(6, 9):
    upload("pc_camera", i, face=False)
    time.sleep(0.7)
show("pc re-probe")
upload("pi_camera", 4, face=True)
st = show("pi sees face")
check("stays on Pi while it sees the user", st["active_source"] == "pi_camera")
check("t_absent reset by the Pi detection", st["t_absent_s"] < 2)

print("\n── Step 6: dwell expires (6s) → unconditional return to PC camera ──")
seq = 5
while True:
    upload("pi_camera", seq, face=True)
    seq += 1
    st = show(f"pi dwell {st['dwell_s']}s")
    if st["active_source"] == "pc_camera":
        break
    if st["dwell_s"] > 8:
        check("dwell expired within bounds", False, "never returned to PC")
        break
    time.sleep(0.7)
st = arbiter()
check("returned to PC after pi_max_dwell_seconds=6", st["active_source"] == "pc_camera",
      f"reason={st['last_switch_reason']}")

print("\n── Step 7: what the web console header chip reads (GET /app/state) ──")
fusion = client.get("/app/state").json()["fusion"]
print("  fusion.presence =", fusion["presence"])
print("  fusion.emotion.source =", fusion["emotion"]["source"])
check("presence block exposed to the LLM/console", "user_absent_s" in fusion["presence"])

print("\n" + ("🎉 ALL CHECKS PASSED" if PASS else "⚠️  SOME CHECKS FAILED"))
sys.exit(0 if PASS else 1)
