"""
voice_loop.py
=============
语音聊天循环 — 用户说话 → Whisper 识别 → 带记忆的 Chat Agent → TTS 回复

两种运行方式：
    1. 内嵌模式（推荐）：pc/server.py 启动时自动在后台线程运行
    2. 独立模式：单独运行，通过 HTTP POST 与服务器通信

独立运行：
    python voice_loop.py            # 手动模式
    python voice_loop.py --vad      # VAD 自动模式
"""

import json
import sys
import requests
import logging

from voice.stt import record_and_transcribe
from voice.tts import speak

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PC_SERVER = "http://127.0.0.1:8000"


# ── 内嵌模式（被 pc/server.py 的 startup 事件调用）──────────────────────────
def voice_loop_thread(
    get_history=None,
    get_state=None,
    update_history=None,
    chat_lock=None,
):
    """
    语音聊天循环 — 在服务器后台线程中运行。
    直接调用 run_chat()，不走 HTTP，不抢传感器的 agent_lock。

    参数：
        get_history:       callable → 返回当前对话历史 list[dict]
        get_state:         callable → 返回最新传感器融合状态 dict
        update_history:    callable(new_history) → 更新对话历史
        chat_lock:         threading.Lock → 保护历史读写
    """
    from pc.agent import run_chat

    print("[Voice] 语音聊天循环启动 (VAD 模式)")
    print("[Voice] 说话即自动录音，停顿自动结束")

    while True:
        try:
            text = record_and_transcribe(mode="vad")
            if not text:
                continue

            print(f"  🗣 用户: {text}")

            # 获取当前对话历史和传感器状态
            history = []
            state = None
            if get_history and chat_lock:
                with chat_lock:
                    history = get_history()
                    if get_state:
                        state = get_state()

            # 调用带记忆的 Chat Agent（blocking 在子线程中没问题）
            action, updated_history = run_chat(text, history, state)

            # 更新对话历史
            if update_history and chat_lock:
                with chat_lock:
                    update_history(updated_history)

            reply = action.get("result", "")
            tool = action.get("tool", "noop")
            print(f"  💬 Pip: {reply}")
            if tool != "noop":
                print(f"  🔧 工具: {tool}({action.get('args', {})})")

            # TTS 播放回复（blocking 在子线程中没问题）
            if reply:
                try:
                    speak(reply)
                except Exception as e:
                    logger.warning("[Voice] TTS 播放失败: %s", e)

        except KeyboardInterrupt:
            print("\n[Voice] 退出语音聊天")
            break
        except Exception as e:
            logger.error("[Voice] 循环异常: %s", e, exc_info=True)
            continue


# ── 独立模式（通过 HTTP 与服务器通信）──────────────────────────────────────
def send_voice_command(text: str) -> dict:
    """把识别出的文字发给 FastAPI /voice 端点"""
    try:
        resp = requests.post(
            f"{PC_SERVER}/voice",
            json={"text": text},
            timeout=60,
        )
        return resp.json()
    except Exception as e:
        print(f"  ❌ 发送失败: {e}")
        return {}


def main():
    use_vad = "--vad" in sys.argv or "-v" in sys.argv
    mode = "vad" if use_vad else "manual"

    print("=" * 50)
    print("  🎙  Desktop Pet 语音聊天模式")
    if use_vad:
        print("  模式: VAD 自动检测（说话即录音，停顿自动结束）")
    else:
        print("  模式: 手动（按 Enter 开始/停止录音）")
        print("  提示: 使用 --vad 参数启用自动模式")
    print("  输入 q 退出")
    print("=" * 50)

    try:
        requests.get(f"{PC_SERVER}/", timeout=3)
        print("  ✅ 服务器在线\n")
    except Exception:
        print(f"  ❌ 无法连接服务器 {PC_SERVER}")
        print("  请先运行：python pc/server.py\n")
        return

    while True:
        print(f"\n─── 等待语音 [{mode}]（输入 q 退出）───")

        if not use_vad:
            cmd = input("  > 按 Enter 开始录音，或输入 q 退出: ").strip().lower()
            if cmd == "q":
                print("  👋 退出语音模式")
                break
        else:
            print("  > 说话即自动录音，或输入 q 退出")
            try:
                cmd = input("  > 按 Enter 开始监听，输入 q 退出: ").strip().lower()
                if cmd == "q":
                    print("  👋 退出语音模式")
                    break
            except EOFError:
                break

        text = record_and_transcribe(mode=mode)
        if not text:
            print("  ⚠️  未识别到内容，请重试")
            continue

        print(f"  🗣 用户: {text}")
        result = send_voice_command(text)

        if result:
            action = result.get("action", {})
            reply = action.get("result", "")
            tool = action.get("tool", "noop")
            print(f"  💬 Pip: {reply}")
            if tool != "noop":
                print(f"  🔧 工具: {tool}({action.get('args', {})})")
            # TTS 播放回复
            if reply:
                try:
                    speak(reply)
                except Exception:
                    pass
        print()


if __name__ == "__main__":
    main()
