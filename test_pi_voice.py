"""
test_pi_voice.py
================
从 PC 端发送 HTTP 请求，测试 Pi 上的 /speak 接口是否能真正发出声音。

使用方式：
    python test_pi_voice.py

前提：Pi 上已启动 pi/server.py
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import requests
import time
import os

# ── Pi 地址配置（从环境变量读取，或使用默认值）────────────────────────────────
PI_ADDRESS = os.getenv("PI_ADDRESS", "http://100.78.146.71:8000")


def test_speak(text: str, tone: str = "normal") -> dict:
    """向 Pi 发送 speak 指令，返回响应"""
    url = f"{PI_ADDRESS}/speak"
    payload = {"text": text, "tone": tone}
    print(f"\n📤 发送请求到 {url}")
    print(f"   内容: {payload}")
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        print(f"✅ 响应: {resp.json()}")
        return resp.json()
    except requests.exceptions.ConnectionError:
        print(f"❌ 连接失败：Pi 可能未启动服务，或 IP 地址不对")
        print(f"   当前 PI_ADDRESS={PI_ADDRESS}")
        print(f"   可通过环境变量覆盖：export PI_ADDRESS=http://<pi_ip>:8000")
        raise
    except requests.exceptions.Timeout:
        print(f"❌ 请求超时：Pi 可能卡住了")
        raise
    except Exception as e:
        print(f"❌ 未知错误: {e}")
        raise


def test_health() -> bool:
    """检查 Pi 服务是否在线"""
    url = f"{PI_ADDRESS}/"
    print(f"🔍 检查 Pi 服务状态：{url}")
    try:
        resp = requests.get(url, timeout=5)
        data = resp.json()
        print(f"✅ Pi 在线：{data}")
        return True
    except Exception as e:
        print(f"❌ Pi 离线或服务未启动：{e}")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("  Pi 语音输出测试脚本")
    print("=" * 50)

    # Step 1: 健康检查
    if not test_health():
        print("\n⚠️  请先在 Pi 上启动服务：")
        print("    uvicorn pi_server:app --host 0.0.0.0 --port 8000")
        exit(1)

    print("\n--- 测试 1: 普通语气 ---")
    test_speak("你好，我是你的桌面宠物，测试正常！", tone="normal")
    time.sleep(3)

    print("\n--- 测试 2: 友好语气 ---")
    test_speak("你已经连续使用电脑一小时了，记得休息哦！", tone="friendly")
    time.sleep(4)

    print("\n--- 测试 3: 警告语气 ---")
    test_speak("警告！你已经超时使用设备，请立刻休息！", tone="warning")
    time.sleep(3)

    print("\n✅ 所有语音测试完成！")
    print("   如果 Pi 那边没有声音，请检查：")
    print("   1. pi_server.py 的 /speak 路由是否真正调用了 TTS")
    print("   2. Pi 的音频输出设备是否正常（aplay -l）")
    print("   3. Pi 上是否安装了 espeak-ng 或其他 TTS 工具")
