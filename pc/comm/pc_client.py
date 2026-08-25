"""
pc/comm/pc_client.py
====================
PC-side app usage data push script (Windows / macOS).

Collects the current active window's app name and usage duration every N seconds,
POSTs to pc/server.py's /pc/upload endpoint.

Features:
    - Get current foreground window's app name (Windows API / macOS lsappinfo)
    - Track continuous usage duration of the same app (identity = process name,
      so tab/document title changes don't reset the timer; a switch is only
      committed after two consecutive samples agree)
    - Idle detection via GetLastInputInfo (Windows) / HIDIdleTime (macOS):
      time is not counted and continuous use resets once the user goes idle
    - Accumulate today's total usage duration, persisted to disk so a restart
      doesn't zero it out

How to start:
    python pc/comm/pc_client.py

Note: This script runs on the same PC as api_server,
      so localhost:8001 is sufficient.
"""

import json
import os
import platform
import sys
import time
import requests
from datetime import datetime
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from comm.auth import get_secret_headers

# ── Configuration ───────────────────────────────────────────────────────────
# pc_client runs on the same machine as pc/server.py, so it talks to
# localhost by default. PC_BASE_URL in .env is the Pi-facing address (this
# machine's LAN IP, which changes with DHCP) and must not be reused here.
PC_SERVER_BASE_URL = os.getenv(
    "PC_CLIENT_BASE_URL", "http://localhost:8001"
).rstrip("/")
API_URL = f"{PC_SERVER_BASE_URL}/pc/upload"
SEND_INTERVAL = max(
    0.1, float(os.getenv("PC_USAGE_UPLOAD_INTERVAL_SECONDS", "10"))
)
# Beyond this much keyboard/mouse inactivity the elapsed slice is not counted
# and continuous use resets (user walked away / locked the screen)
IDLE_AFTER_SECONDS = max(
    5.0, float(os.getenv("PC_USAGE_IDLE_AFTER_SECONDS", "60"))
)
# Cap a single elapsed slice so a suspended process can't inflate today_total
MAX_SAMPLE_SECONDS = 60.0
# Persisted daily totals (survives client restarts within the same day)
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".usage_state.json")

# ── Platform-specific foreground-app detection ──────────────────────────────
_SYSTEM = platform.system()

if _SYSTEM == "Windows":
    import ctypes
    import ctypes.wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    class _LASTINPUTINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.wintypes.UINT),
            ("dwTime", ctypes.wintypes.DWORD),
        ]

    def _idle_seconds() -> float:
        """Windows: seconds since the last keyboard/mouse input."""
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        elapsed_ms = kernel32.GetTickCount() - info.dwTime
        return max(0.0, elapsed_ms / 1000.0)

    def _get_foreground_app() -> tuple[str, str]:
        """Windows: return (window_title, process_name) of the foreground window."""
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return "", "unknown"

        length = user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

        pid = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        PROCESS_QUERY_INFORMATION = 0x0400
        PROCESS_VM_READ = 0x0010
        process_handle = kernel32.OpenProcess(
            PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid.value
        )
        if not process_handle:
            return title, "unknown"
        try:
            buf = ctypes.create_unicode_buffer(512)
            ctypes.windll.psapi.GetModuleBaseNameW(process_handle, None, buf, 512)
            exe_name = buf.value
            # Remove .exe suffix
            if exe_name.lower().endswith(".exe"):
                exe_name = exe_name[:-4]
            return title, exe_name if exe_name else "unknown"
        finally:
            kernel32.CloseHandle(process_handle)

elif _SYSTEM == "Darwin":
    import subprocess

    def _idle_seconds() -> float:
        """macOS: seconds since the last HID input, from IOHIDSystem's
        HIDIdleTime (nanoseconds since last keyboard/mouse event)."""
        try:
            out = subprocess.run(
                ["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=5
            ).stdout
            for line in out.splitlines():
                if "HIDIdleTime" in line and "=" in line:
                    return max(0.0, int(line.rsplit("=", 1)[1].strip()) / 1e9)
        except Exception:
            pass
        return 0.0

    def _get_foreground_app() -> tuple[str, str]:
        """macOS: frontmost app name via lsappinfo (built-in, no permissions
        needed), falling back to AppleScript (may prompt for Automation
        access once). Window titles aren't available this way, so title
        is returned empty and the app name is used directly."""
        try:
            asn = subprocess.run(
                ["lsappinfo", "front"], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            if asn:
                out = subprocess.run(
                    ["lsappinfo", "info", "-only", "name", asn],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip()
                # output looks like: "name"="Google Chrome"
                if "=" in out:
                    name = out.split("=", 1)[1].strip().strip('"')
                    if name:
                        return "", name
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to get name of '
                 'first application process whose frontmost is true'],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            if out:
                return "", out
        except Exception:
            pass
        return "", "unknown"

else:

    def _idle_seconds() -> float:
        """Unsupported platform: never report idle."""
        return 0.0

    def _get_foreground_app() -> tuple[str, str]:
        """Unsupported platform: report unknown instead of crashing, so the
        start_pc.py exit-watchdog doesn't take the whole stack down."""
        return "", "unknown"


def _friendly_app_name(process_name: str) -> str:
    """
    Map a *stable* process name to a friendly app name.

    Identity is deliberately keyed on the process name only: window titles
    change with every tab/document, which used to make the tracker think the
    user had switched apps and reset the continuous-use timer.
    """
    # Process name → friendly name mapping
    PROCESS_MAP = {
        "chrome": "Google Chrome",
        "firefox": "Firefox",
        "msedge": "Microsoft Edge",
        "Code": "VSCode",
        "pycharm64": "PyCharm",
        "idea64": "IntelliJ IDEA",
        "WeChat": "WeChat",
        "wechat": "WeChat",
        "QQ": "QQ",
        "spotify": "Spotify",
        "notepad": "Notepad",
        "notepad++": "Notepad++",
        "explorer": "File Explorer",
        "cmd": "Command Prompt",
        "powershell": "PowerShell",
        "WindowsTerminal": "Windows Terminal",
        "slack": "Slack",
        "discord": "Discord",
        "zoom": "Zoom",
        "WINWORD": "Microsoft Word",
        "EXCEL": "Microsoft Excel",
        "POWERPNT": "Microsoft PowerPoint",
        "Acrobat": "Adobe Acrobat",
        "photoshop": "Photoshop",
        "figma": "Figma",
    }

    if process_name in PROCESS_MAP:
        return PROCESS_MAP[process_name]

    # Fallback: use process name
    return process_name if process_name and process_name != "unknown" else "Desktop"


# ── State Tracking ──────────────────────────────────────────────────────────
class UsageTracker:
    """Track app usage duration (continuous + today's total).

    - Identity is the process name, not the window title, so tab/document
      title changes no longer reset the continuous timer.
    - A switch only commits after two consecutive samples agree, so one
      sample that happens to catch an alt-tab / taskbar click doesn't reset
      anything.
    - Time is only counted while the user is active (idle detection).
    - Daily totals are persisted to STATE_FILE so restarts don't zero them.
    """

    def __init__(self):
        self._current_proc: str = "unknown"
        self._current_app_start: float = time.time()
        self._today_total_seconds: float = 0.0
        self._per_app_seconds: dict[str, float] = {}   # proc -> seconds today (D1)
        self._today_date: str = datetime.now().strftime("%Y-%m-%d")
        self._last_update: float = time.time()
        self._candidate_proc: str | None = None   # Pending switch (needs 2nd sample)
        self._load_state()

    # ── Persistence (survives restarts within the same day) ─────────────────
    def _load_state(self) -> None:
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
            if state.get("date") == self._today_date:
                self._today_total_seconds = float(state.get("today_total_s", 0.0))
                self._per_app_seconds = {
                    str(k): float(v)
                    for k, v in (state.get("per_app_s") or {}).items()
                }
        except (OSError, ValueError):
            pass   # Missing/corrupt file -> start from zero, that's fine

    def _save_state(self) -> None:
        tmp = STATE_FILE + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({
                    "date": self._today_date,
                    "today_total_s": self._today_total_seconds,
                    "per_app_s": self._per_app_seconds,
                }, f)
            os.replace(tmp, STATE_FILE)
        except OSError:
            pass

    def _snapshot(self) -> dict:
        continuous_seconds = max(0.0, time.time() - self._current_app_start)
        return {
            "current_app": _friendly_app_name(self._current_proc),
            "continuous_time_minutes": round(continuous_seconds / 60, 1),
            "today_total_time_minutes": round(self._today_total_seconds / 60, 1),
            "per_app_today_minutes": {
                _friendly_app_name(proc): round(seconds / 60, 1)
                for proc, seconds in self._per_app_seconds.items()
            },
        }

    def update(self) -> dict:
        """
        Collect current app state, update timers, return usage data.
        Each call interval should be around SEND_INTERVAL seconds.
        """
        now = time.time()

        # Cross-day reset
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._today_date:
            self._today_total_seconds = 0.0
            self._per_app_seconds.clear()
            self._today_date = today

        # Get current foreground app (title unused for identity, see
        # _friendly_app_name)
        _title, process_name = _get_foreground_app()

        # Time elapsed since last sample, capped so a suspended process
        # can't inflate today's total
        elapsed = min(now - self._last_update, MAX_SAMPLE_SECONDS)
        self._last_update = now

        # User idle (or screen locked): don't count the slice, and treat the
        # continuous-use streak as broken - it should measure active use
        if _idle_seconds() >= IDLE_AFTER_SECONDS:
            self._current_app_start = now
            self._candidate_proc = None
            self._save_state()
            return self._snapshot()

        # Credit the elapsed slice to the app that was in front for it,
        # i.e. before handling a switch (D1 per-app breakdown)
        self._per_app_seconds[self._current_proc] = (
            self._per_app_seconds.get(self._current_proc, 0.0) + elapsed
        )
        self._today_total_seconds += elapsed

        # App switch: only commit after two consecutive samples agree, so a
        # single transient sample (alt-tab flicker, OpenProcess hiccup
        # reporting "unknown") doesn't reset the continuous timer
        if process_name != self._current_proc:
            if process_name == self._candidate_proc:
                self._current_proc = process_name
                self._current_app_start = now
                self._candidate_proc = None
            else:
                self._candidate_proc = process_name
        else:
            self._candidate_proc = None

        self._save_state()
        return self._snapshot()


# ── Global tracker instance ────────────────────────────────────────────────
_tracker = UsageTracker()


def get_pc_app_usage() -> dict:
    """Get current PC app usage info (real data)."""
    return _tracker.update()


def send_pc_data() -> None:
    """Collect data and send to server."""
    try:
        pc_data = {
            "device": "pc_001",
            "timestamp": time.time(),
            "app_usage": get_pc_app_usage(),
        }

        headers = get_secret_headers()
        headers["Content-Type"] = "application/json"

        print(f"  → POST {API_URL}")
        print(f"    data: {pc_data['app_usage']}")

        response = requests.post(API_URL, json=pc_data, headers=headers, timeout=30)

        if response.status_code == 200:
            usage = pc_data["app_usage"]
            print(f"  ✅ [{usage['current_app']}] "
                  f"continuous {usage['continuous_time_minutes']}min | "
                  f"today {usage['today_total_time_minutes']}min")
        else:
            print(f"  ❌ HTTP {response.status_code}: {response.text[:200]}")

    except requests.ConnectionError as e:
        print(f"  ❌ Connection failed: server {API_URL} unreachable")
        print(f"     Details: {e}")
    except requests.Timeout:
        print(f"  ❌ Timeout: {API_URL} no response within 30s")
    except requests.RequestException as e:
        print(f"  ❌ Request exception: {e}")


# ── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 45)
    print("  PC Client — Screen Usage Monitor")
    print(f"  Server: {API_URL}")
    print(f"  Interval: {SEND_INTERVAL}s")
    print(f"  Secret: {get_secret_headers().get('X-Pet-Secret', '???')[:8]}...")
    print("=" * 45)

    # Check if server is reachable before starting
    import requests as _req
    try:
        r = _req.get(API_URL.replace("/pc/upload", "/"), timeout=5)
        print(f"  ✅ Server online: {r.json()}")
    except Exception as e:
        print(f"  ❌ Server unreachable: {e}")
        print(f"  Please start first: python pc/server.py or python start_pc.py")

    print("-" * 45)
    try:
        while True:
            send_pc_data()
            time.sleep(SEND_INTERVAL)
    except KeyboardInterrupt:
        print("\n🛑 Client stopped")
