import requests
import time
import datetime
import json

# Configure server endpoint
API_URL = "http://localhost:8000/pc/upload"

# Simulate PC app usage data
def get_pc_app_usage():
    """Simulate fetching current PC app usage information."""
    return {
        "current_app": "VSCode",
        "continuous_time_minutes": round(time.time() % 5, 1),  # Simulated continuous usage time
        "today_total_time_minutes": round(time.time() % 60, 1)  # Simulated total usage time today
    }

def send_pc_data():
    """Send PC data to the server."""
    try:
        # Build payload matching the server schema
        pc_data = {
            # Fix 1: add required device field
            "device": "pc_001",  # Custom device identifier
            # Fix 2: use float Unix timestamp in seconds
            "timestamp": time.time(),
            "app_usage": get_pc_app_usage()
        }

        # Send POST request
        response = requests.post(
            API_URL,
            json=pc_data,  # Auto-serialize JSON with proper Content-Type
            timeout=5
        )

        if response.status_code == 200:
            print(f"✅ Data sent successfully: {response.json()}")
            print(f"📤 Sent payload: {json.dumps(pc_data, indent=2, ensure_ascii=False)}")
        else:
            print(f"❌ Error {response.status_code}: {response.text}")

    except Exception as e:
        print(f"❌ Request exception: {str(e)}")

if __name__ == "__main__":
    print("✅ PC client started (format fixed)")
    print("---------------------------------")
    try:
        while True:
            send_pc_data()
            time.sleep(3)  # Send once every 3 seconds
    except KeyboardInterrupt:
        print("\n🛑 Client stopped")