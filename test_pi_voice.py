"""
test_pi_voice.py
================
Send HTTP requests from PC to test if Pi's /speak endpoint can actually produce sound.

Usage:
    python test_pi_voice.py

Prerequisite: Pi has started pi/server.py
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import requests
import time
import os

# ── Pi address configuration (read from environment variable, or use default) ──
PI_ADDRESS = os.getenv("PI_ADDRESS", "http://100.78.146.71:8000")


def request_speak(text: str, tone: str = "normal") -> dict:
    """Send speak command to Pi, return response"""
    url = f"{PI_ADDRESS}/speak"
    payload = {"text": text, "tone": tone}
    print(f"\n📤 Sending request to {url}")
    print(f"   Content: {payload}")
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        print(f"✅ Response: {resp.json()}")
        return resp.json()
    except requests.exceptions.ConnectionError:
        print(f"❌ Connection failed: Pi may not have started the service, or IP address is wrong")
        print(f"   Current PI_ADDRESS={PI_ADDRESS}")
        print(f"   Can override via environment variable: export PI_ADDRESS=http://<pi_ip>:8000")
        raise
    except requests.exceptions.Timeout:
        print(f"❌ Request timeout: Pi may be stuck")
        raise
    except Exception as e:
        print(f"❌ Unknown error: {e}")
        raise


def check_health() -> bool:
    """Check if Pi service is online"""
    url = f"{PI_ADDRESS}/"
    print(f"🔍 Checking Pi service status: {url}")
    try:
        resp = requests.get(url, timeout=5)
        data = resp.json()
        print(f"✅ Pi online: {data}")
        return True
    except Exception as e:
        print(f"❌ Pi offline or service not started: {e}")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("  Pi Voice Output Test Script")
    print("=" * 50)

    # Step 1: Health check
    if not check_health():
        print("\n⚠️  Please start the service on Pi first:")
        print("    uvicorn pi_server:app --host 0.0.0.0 --port 8000")
        exit(1)

    print("\n--- Test 1: Normal tone ---")
    request_speak("Hello, I'm your desktop pet, test successful!", tone="normal")
    time.sleep(3)

    print("\n--- Test 2: Friendly tone ---")
    request_speak("You've been using the computer for an hour, remember to take a break!", tone="friendly")
    time.sleep(4)

    print("\n--- Test 3: Warning tone ---")
    request_speak("Warning! You've been using the device too long, please rest immediately!", tone="warning")
    time.sleep(3)

    print("\n✅ All voice tests completed!")
    print("   If there was no sound from Pi, please check:")
    print("   1. Whether pi_server.py's /speak route actually calls TTS")
    print("   2. Whether Pi's audio output device is working (aplay -l)")
    print("   3. Whether espeak-ng or other TTS tools are installed on Pi")
