import requests
import time

# ===================== Only change this part =====================
PC_IP = "100.65.93.94"   # Your PC's Tailscale IP
SEND_INTERVAL = 2        # Send once every few seconds (2 seconds now)
# ================================================================

URL = f"http://{PC_IP}:8000/pi/upload"

# Continuous sending loop
print("Starting scheduled data upload to PC...")
while True:
    try:
        # Data to send (you can replace this with real sensor data)
        send_data = {
            "device": "raspberry_pi_01",
            "timestamp": 1778571200,

            "emotion": {
                "emotion": "tired",
                "confidence": 0.91,
                "face_detected": True
            },

            "safety": {
                "edge_detected": False,
                "obstacle_detected": False,
                "safe_distance_cm": 24.5
            },

            "voice": {
                "user_speaking": False,
                "last_command": "move forward"
            }
        }

        # Send the request
        res = requests.post(URL, json=send_data, timeout=5)
        print(f"✅ Send succeeded | Response: {res.json()}")

    except Exception as e:
        print(f"❌ Send failed: {e}")

    # Wait before sending the next request
    time.sleep(SEND_INTERVAL)
