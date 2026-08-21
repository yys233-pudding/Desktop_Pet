"""
pc/comm/pc_client.py
====================
PC-side app usage data push script (Windows / macOS).

Collects the current active window's app name and usage duration every N seconds,
POSTs to pc/server.py's /pc/upload endpoint.

Features:
    - Get current foreground window's app name (Windows API / macOS lsappinfo)
    - Track continuous usage duration of the same app
    - Accumulate today's total usage duration (in-memory, resets on restart)

How to start:
    python pc/comm/pc_client.py

Note: This script runs on the same PC as api_server,
      so localhost:8001 is sufficient.
"""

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
PC_SERVER_BASE_URL = os.getenv("PC_BASE_URL", "http://localhost:8001").rstrip("/")
API_URL = f"{PC_SERVER_BASE_URL}/pc/upload"
SEND_INTERVAL = max(
    0.1, float(os.getenv("PC_USAGE_UPLOAD_INTERVAL_SECONDS", "10"))
)

# ── Platform-specific foreground-app detection ──────────────────────────────
_SYSTEM = platform.system()

if _SYSTEM == "Windows":
    import ctypes
    import ctypes.wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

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

    def _get_foreground_app() -> tuple[str, str]:
        """Unsupported platform: report unknown instead of crashing, so the
        start_pc.py exit-watchdog doesn't take the whole stack down."""
        return "", "unknown"


def _window_title_to_app_name(title: str, process_name: str) -> str:
    """
    Infer a friendly app name from window title and process name.
    Prefers process name, then extracts more info from title.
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

    # Try to extract from window title (format is usually "Document Name - App Name")
    if " - " in title:
        app_part = title.rsplit(" - ", 1)[-1].strip()
        if app_part:
            return app_part

    # Fallback: use process name
    return process_name if process_name and process_name != "unknown" else "Desktop"


# ── State Tracking ──────────────────────────────────────────────────────────
class UsageTracker:
    """Track app usage duration (continuous + today's total)."""

    def __init__(self):
        self._current_app: str = "unknown"
        self._current_app_start: float = time.time()
        self._today_total_seconds: float = 0.0
        self._per_app_seconds: dict[str, float] = {}   # app → seconds today (D1)
        self._today_date: str = datetime.now().strftime("%Y-%m-%d")
        self._last_update: float = time.time()

    def update(self) -> dict:
        """
        Collect current app state, update timer, return usage data.
        Each call interval should be around SEND_INTERVAL seconds.
        """
        now = time.time()

        # Cross-day reset
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._today_date:
            self._today_total_seconds = 0.0
            self._per_app_seconds.clear()
            self._today_date = today

        # Get current foreground app
        title, process_name = _get_foreground_app()
        app_name = _window_title_to_app_name(title, process_name)

        # Calculate time elapsed since last sample
        elapsed = now - self._last_update
        self._last_update = now

        # Credit the elapsed slice to the app that was actually in front for it,
        # i.e. before handling a switch (D1 per-app breakdown)
        self._per_app_seconds[self._current_app] = (
            self._per_app_seconds.get(self._current_app, 0.0) + elapsed
        )

        # App switch → reset continuous timer
        if app_name != self._current_app:
            self._current_app = app_name
            self._current_app_start = now

        # Accumulate today's total usage (counting as long as there's a foreground window)
        self._today_total_seconds += elapsed

        # Calculate continuous usage duration
        continuous_seconds = now - self._current_app_start

        return {
            "current_app": app_name,
            "continuous_time_minutes": round(continuous_seconds / 60, 1),
            "today_total_time_minutes": round(self._today_total_seconds / 60, 1),
            "per_app_today_minutes": {
                app: round(seconds / 60, 1)
                for app, seconds in self._per_app_seconds.items()
            },
        }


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
