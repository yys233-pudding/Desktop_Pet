"""
voice_loop.py
=============
Voice chat loop — user speaks → Whisper recognition → Chat Agent with memory → TTS reply

Two ways to run:
    1. Embedded mode (recommended): pc/server.py auto-runs it in a background thread at startup
    2. Standalone mode: runs independently, communicates with server via HTTP POST

Standalone run:
    python voice_loop.py            # Manual mode
    python voice_loop.py --vad      # VAD auto mode
"""

import json
import sys
import requests
import logging

from voice.stt import record_and_transcribe
from voice.tts import speak
from voice.dialogue import DIALOGUE_IDLE_TIMEOUT, WAKE_PREFIX, split_wake_prefix

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PC_SERVER = "http://127.0.0.1:8000"


def _accept_utterance(text: str, dialogue_active: bool) -> tuple[bool, str]:
    """Apply wake-prefix gating and return ``(accepted, command)``."""
    awakened, command = split_wake_prefix(text)
    if dialogue_active:
        return True, command if awakened else text.strip()
    return awakened, command


def _reply_from_action(action: dict) -> str:
    if action.get("tool") in {"play_voice", "robot_speak"}:
        return str(action.get("result", ""))
    return str(action.get("speak_text") or action.get("result", ""))


# ── Embedded Mode (called by pc/server.py startup event) ────────────────────
def voice_loop_thread(
    get_history=None,
    get_state=None,
    update_history=None,
    chat_lock=None,
):
    """
    Voice chat loop — runs in server background thread.
    Directly calls run_chat(), no HTTP, does not compete with sensor agent_lock.

    Parameters:
        get_history:       callable → returns current chat history list[dict]
        get_state:         callable → returns latest sensor fusion state dict
        update_history:    callable(new_history) → updates chat history
        chat_lock:         threading.Lock → protects history read/write
    """
    from pc.agent import run_chat

    print("[Voice] Voice chat loop started (VAD mode)")
    print(f"[Voice] Say {WAKE_PREFIX!r} to start; follow-ups remain open for {DIALOGUE_IDLE_TIMEOUT:.1f}s")

    dialogue_active = False
    while True:
        try:
            text = record_and_transcribe(
                mode="vad",
                speech_wait_timeout=DIALOGUE_IDLE_TIMEOUT if dialogue_active else None,
            )
            if not text:
                if dialogue_active:
                    dialogue_active = False
                    print(f"[Voice] Dialogue timed out; say {WAKE_PREFIX!r} again")
                continue

            accepted, text = _accept_utterance(text, dialogue_active)
            if not accepted:
                print(f"  💤 Ignored; say {WAKE_PREFIX!r} first")
                continue
            if not text:
                dialogue_active = True
                speak("Yes?")
                continue

            print(f"  🗣 User: {text}")

            # Get current chat history and sensor state
            history = []
            state = None
            if get_history and chat_lock:
                with chat_lock:
                    history = get_history()
                    if get_state:
                        state = get_state()

            # Call Chat Agent with memory (blocking is fine in sub-thread)
            action, updated_history = run_chat(text, history, state)

            # Update chat history
            if update_history and chat_lock:
                with chat_lock:
                    update_history(updated_history)

            reply = _reply_from_action(action)
            tool = action.get("tool", "noop")
            print(f"  💬 Pip: {reply}")
            if tool != "noop":
                print(f"  🔧 Tool: {tool}({action.get('args', {})})")

            # TTS play reply (blocking is fine in sub-thread)
            if reply:
                try:
                    speak(reply)
                except Exception as e:
                    logger.warning("[Voice] TTS playback failed: %s", e)

            dialogue_active = not bool(action.get("dialogue_ended", True))

        except KeyboardInterrupt:
            print("\n[Voice] Exiting voice chat")
            break
        except Exception as e:
            logger.error("[Voice] Loop exception: %s", e, exc_info=True)
            continue


# ── Standalone Mode (communicates with server via HTTP) ─────────────────────
def send_voice_command(text: str) -> dict:
    """Send recognized text to FastAPI /voice endpoint"""
    try:
        resp = requests.post(
            f"{PC_SERVER}/voice",
            json={"text": text},
            timeout=60,
        )
        return resp.json()
    except Exception as e:
        print(f"  ❌ Send failed: {e}")
        return {}


def main():
    use_vad = "--vad" in sys.argv or "-v" in sys.argv
    mode = "vad" if use_vad else "manual"

    print("=" * 50)
    print("  🎙  Desktop Pet Voice Chat Mode")
    if use_vad:
        print("  Mode: VAD auto-detection (speaking auto-records, pausing auto-stops)")
    else:
        print("  Mode: Manual (press Enter to start/stop recording)")
        print("  Tip: Use --vad flag to enable auto mode")
    print("  Enter q to quit")
    print("=" * 50)

    try:
        requests.get(f"{PC_SERVER}/", timeout=3)
        print("  ✅ Server online\n")
    except Exception:
        print(f"  ❌ Cannot connect to server {PC_SERVER}")
        print("  Please run first: python pc/server.py\n")
        return

    dialogue_active = False
    while True:
        print(f"\n─── Waiting for speech [{mode}] (enter q to quit) ───")

        if not use_vad:
            cmd = input("  > Press Enter to start recording, or enter q to quit: ").strip().lower()
            if cmd == "q":
                print("  👋 Exiting voice mode")
                break
        else:
            print("  > Speaking auto-records, or enter q to quit")
            try:
                cmd = input("  > Press Enter to start listening, enter q to quit: ").strip().lower()
                if cmd == "q":
                    print("  👋 Exiting voice mode")
                    break
            except EOFError:
                break

        text = record_and_transcribe(
            mode=mode,
            speech_wait_timeout=(
                DIALOGUE_IDLE_TIMEOUT if use_vad and dialogue_active else None
            ),
        )
        if not text:
            if dialogue_active:
                dialogue_active = False
                print(f"  🔒 Dialogue timed out; say {WAKE_PREFIX!r} again")
            print("  ⚠️  No content recognized, please try again")
            continue

        accepted, text = _accept_utterance(text, dialogue_active)
        if not accepted:
            print(f"  💤 Ignored; say {WAKE_PREFIX!r} first")
            continue
        if not text:
            dialogue_active = True
            speak("Yes?")
            continue

        print(f"  🗣 User: {text}")
        result = send_voice_command(text)

        if result:
            action = result.get("action", {})
            reply = str(result.get("speak_text") or _reply_from_action(action))
            tool = action.get("tool", "noop")
            print(f"  💬 Pip: {reply}")
            if tool != "noop":
                print(f"  🔧 Tool: {tool}({action.get('args', {})})")
            # TTS play reply
            if reply:
                try:
                    speak(reply)
                except Exception:
                    pass
            dialogue_active = not bool(result.get("dialogue_ended", True))
        print()


if __name__ == "__main__":
    main()
