"""
pc/comm/pc_client.py
====================
PC 端应用使用数据推送脚本（运行在 Windows PC 上）。

每隔 N 秒采集当前活跃窗口的应用名和使用时长，
POST 到 pc/server.py 的 /pc/upload 端点。

功能：
    - 获取当前前台窗口的应用名（Windows API）
    - 追踪同一应用的连续使用时长
    - 累计今日总使用时长（进程内记录，重启归零）

启动方式：
    python pc/comm/pc_client.py

注意：此脚本与 api_server 运行在同一台 PC 上，
      使用 localhost:8000 即可。
"""

import ctypes
import ctypes.wintypes
import os
import sys
import time
import requests
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from comm.auth import get_secret_headers

# ── 配置 ──────────────────────────────────────────────────────────────────────
API_URL = "http://localhost:8001/pc/upload"
SEND_INTERVAL = 10  # 每 N 秒采集并发送一次

# ── Windows API ───────────────────────────────────────────────────────────────
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def _get_foreground_window_title() -> str:
    """获取当前前台窗口的标题。"""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    if length == 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _get_foreground_process_name() -> str:
    """获取当前前台窗口的进程名（如 'chrome', 'Code', 'WeChat'）。"""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "unknown"

    # 获取进程 ID
    pid = ctypes.wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

    # 打开进程获取可执行文件名
    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    process_handle = kernel32.OpenProcess(
        PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid.value
    )
    if not process_handle:
        return "unknown"

    try:
        buf = ctypes.create_unicode_buffer(512)
        psapi = ctypes.windll.psapi
        psapi.GetModuleBaseNameW(process_handle, None, buf, 512)
        exe_name = buf.value
        # 去掉 .exe 后缀，转小写
        if exe_name.lower().endswith(".exe"):
            exe_name = exe_name[:-4]
        return exe_name if exe_name else "unknown"
    finally:
        kernel32.CloseHandle(process_handle)


def _window_title_to_app_name(title: str, process_name: str) -> str:
    """
    从窗口标题和进程名推断友好应用名。
    优先用进程名，再从标题提取更多信息。
    """
    # 进程名 → 友好名映射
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

    # 尝试从窗口标题提取（格式通常是 "文档名 - 应用名"）
    if " - " in title:
        app_part = title.rsplit(" - ", 1)[-1].strip()
        if app_part:
            return app_part

    # 兜底：用进程名
    return process_name if process_name and process_name != "unknown" else "Desktop"


# ── 状态追踪 ──────────────────────────────────────────────────────────────────
class UsageTracker:
    """追踪应用使用时长（连续 + 今日累计）。"""

    def __init__(self):
        self._current_app: str = "unknown"
        self._current_app_start: float = time.time()
        self._today_total_seconds: float = 0.0
        self._today_date: str = datetime.now().strftime("%Y-%m-%d")
        self._last_update: float = time.time()

    def update(self) -> dict:
        """
        采集当前应用状态，更新计时器，返回使用数据。
        每次调用间隔应在 SEND_INTERVAL 秒左右。
        """
        now = time.time()

        # 跨天重置
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._today_date:
            self._today_total_seconds = 0.0
            self._today_date = today

        # 获取当前前台应用
        title = _get_foreground_window_title()
        process_name = _get_foreground_process_name()
        app_name = _window_title_to_app_name(title, process_name)

        # 计算上次采样到现在的时间差
        elapsed = now - self._last_update
        self._last_update = now

        # 应用切换 → 重置连续计时
        if app_name != self._current_app:
            self._current_app = app_name
            self._current_app_start = now

        # 累加今日总使用时长（只要有前台窗口就在计时）
        self._today_total_seconds += elapsed

        # 计算连续使用时长
        continuous_seconds = now - self._current_app_start

        return {
            "current_app": app_name,
            "continuous_time_minutes": round(continuous_seconds / 60, 1),
            "today_total_time_minutes": round(self._today_total_seconds / 60, 1),
        }


# ── 全局 tracker 实例 ─────────────────────────────────────────────────────────
_tracker = UsageTracker()


def get_pc_app_usage() -> dict:
    """获取当前 PC 应用使用信息（真实数据）。"""
    return _tracker.update()


def send_pc_data() -> None:
    """采集数据并发送到服务器。"""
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
                  f"连续 {usage['continuous_time_minutes']}min | "
                  f"今日 {usage['today_total_time_minutes']}min")
        else:
            print(f"  ❌ HTTP {response.status_code}: {response.text[:200]}")

    except requests.ConnectionError as e:
        print(f"  ❌ 连接失败: 服务器 {API_URL} 不可达")
        print(f"     详情: {e}")
    except requests.Timeout:
        print(f"  ❌ 超时: {API_URL} 30s 内无响应")
    except requests.RequestException as e:
        print(f"  ❌ 请求异常: {e}")


# ── 入口 ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 45)
    print("  PC Client — 屏幕使用监控")
    print(f"  服务器: {API_URL}")
    print(f"  间隔:   {SEND_INTERVAL}s")
    print(f"  Secret: {get_secret_headers().get('X-Pet-Secret', '???')[:8]}...")
    print("=" * 45)

    # 启动前检查服务器是否可达
    import requests as _req
    try:
        r = _req.get(API_URL.replace("/pc/upload", "/"), timeout=5)
        print(f"  ✅ 服务器在线: {r.json()}")
    except Exception as e:
        print(f"  ❌ 服务器不可达: {e}")
        print(f"  请先启动 python pc/server.py 或 python start_pc.py")

    print("-" * 45)
    try:
        while True:
            send_pc_data()
            time.sleep(SEND_INTERVAL)
    except KeyboardInterrupt:
        print("\n🛑 Client stopped")
