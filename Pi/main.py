from flask import Flask, request
import requests

app = Flask(__name__)

ESP32_URL = "http://<ESP32_IP>/cmd"  # Change to ESP32 address

@app.route("/cmd", methods=["POST"])
def cmd():
    data = request.json

    print("Received:", data)

    # forward to ESP32
    try:
        requests.post(ESP32_URL, json=data)
    except:
        print("ESP32 not reachable")

    return {"status": "ok"}

app.run(host="0.0.0.0", port=5000)
