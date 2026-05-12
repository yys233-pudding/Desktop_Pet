from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, Literal
import json
import uvicorn

app = FastAPI()

# =====================================
# Global State (Merged Data)
# =====================================

combined_state = {
    "pi": None,   # Pi: emotion, safety, voice, device, timestamp
    "pc": None    # PC: app_usage
}

# =====================================
# Emotion State
# =====================================

class EmotionState(BaseModel):

    emotion: Literal[
        "happy",
        "sad",
        "neutral",
        "tired",
        "angry",
        "stressed"
    ]

    confidence: float
    face_detected: bool


# =====================================
# Safety State
# =====================================

class SafetyState(BaseModel):

    edge_detected: bool
    obstacle_detected: bool

    safe_distance_cm: Optional[float] = None


# =====================================
# Voice State
# =====================================

class VoiceState(BaseModel):

    user_speaking: bool
    last_command: Optional[str] = None


# =====================================
# PC App Usage State
# =====================================

class PCAppUsage(BaseModel):

    current_app: str
    continuous_time_minutes: float
    today_total_time_minutes: float


# =====================================
# Pi Fusion State
# =====================================

class PiData(BaseModel):

    device: str
    timestamp: float
    emotion: EmotionState
    safety: SafetyState
    voice: VoiceState
    app_usage: Optional[PCAppUsage] = None


# =====================================
# PC Data
# =====================================

class PCData(BaseModel):

    device: str
    timestamp: float
    app_usage: PCAppUsage


# =====================================
# API Endpoint
# =====================================

@app.post("/pi/upload")
async def upload_pi_data(data: PiData):

    print("\n==============================")
    print("Received Raspberry Pi state JSON")
    print("==============================")

    combined_state["pi"] = data.model_dump()

    print(data.model_dump())

    return {
        "code": 200,
        "msg": "Pi state received"
    }


@app.post("/pc/upload")
async def upload_pc_data(data: PCData):

    print("\n==============================")
    print("Received PC data:", json.dumps(data.model_dump(), ensure_ascii=False))
    print("==============================")

    # Data fusion: merge PC app_usage into Pi data
    if combined_state["pi"] is not None:
        combined_state["pi"]["app_usage"] = data.app_usage.model_dump()
        print("\n>>> [Fusion Check] Merged Pi data:")
        print(f">>>   Current app: {data.app_usage.current_app}")
        print(f">>>   Continuous usage: {data.app_usage.continuous_time_minutes} minutes")
        print(f">>>   Total today: {data.app_usage.today_total_time_minutes} minutes")
        print(f">>>   Emotion state: {combined_state['pi'].get('emotion', {}).get('emotion', 'unknown')}")
        print(f">>>   Full merged data: {combined_state['pi']}")
    else:
        print("\n>>> [Warning] Pi data has not been uploaded yet; cannot merge")

    return {
        "code": 200,
        "msg": "PC state received"
    }


# =====================================
# Run FastAPI
# =====================================

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )