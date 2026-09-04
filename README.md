# Desktop Pet Robot — LLM Brain 🧠

[English](#english) | [中文](#中文)

---

<a id="english"></a>

## English

### Overview

This repository contains the **LLM decision-making module** for the Desktop Pet Robot (Group 15). It runs on PC and acts as the "brain" of the robot — receiving sensor state data, making decisions via LLM, and outputting tool calls to control the robot's voice, movement, and expressions.

```
Sensor data (emotion / screen time / edge detection)
        ↓
   LLM Agent (LangGraph)
        ↓ tool call (JSON)
   Raspberry Pi (execute hardware actions)
```

---

### System Architecture

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│  PC (this repo)                                                                   │
│                                                                                   │
│  start_pc.py ──┬── pc/server.py  (FastAPI, port 8001)                             │
│                │       ├── pc/agent.py (LangGraph)                                │
│                │       ├── pc/tools.py (MCP tools)                                │
│                │       └── pc/console.py + static/console.html (web console, /app)│
│                ├── pc/comm/pc_client.py (screen monitor)                          │
│                ├── pc/vision/emotion_detector.py (DeepFace camera loop)           │
│                └── pc/vision/vision_adapter.py (snapshot → /vision/upload)        │
│                                                                                   │
└──────────────────────┬────────────────────────────────────────────────────────────┘
                       │ HTTP (with X-Pet-Secret auth)
                       ▼
┌─────────────────────────────────────────────────────────┐
│  Raspberry Pi                                           │
│                                                         │
│  pi/start.py ──┬── pi/server.py     (FastAPI, port 8000)│
│                ├── pi/comm/pi_post.py (sensor push)     │
│                └── pi/voice_loop.py  (mic → PC → TTS)   │
└─────────────────────────────────────────────────────────┘
```

---

### File Descriptions (by execution order)

#### 1. Entry Points

| File | Purpose |
|------|---------|
| [start_pc.py](start_pc.py) | **PC one-click launcher.** Starts the server, PC usage monitor, DeepFace worker, and Vision adapter as four subprocesses. Their logs share one terminal; Ctrl+C stops all four. |
| [pi/start.py](pi/start.py) | **Pi one-click launcher.** Starts `pi/server.py`, `pi/comm/pi_post.py`, and `pi/voice_loop.py` as subprocesses. |

#### 2. PC Core — `pc/`

| File | Purpose |
|------|---------|
| [pc/server.py](pc/server.py) | **FastAPI server (port 8001).** The central hub. Receives sensor data from Pi (`POST /pi/upload`) and screen usage from PC (`POST /pc/upload`), fuses them into a unified state, and triggers the LangGraph agent for decisions. Also exposes `POST /voice` for voice chat and `POST /transcribe` for STT (audio → text via Whisper). Loads/saves chat history to `chat_history.json`. |
| [pc/agent.py](pc/agent.py) | **LangGraph agent definition.** Two agents built as explicit `StateGraph` state machines — an `llm` node ⇄ `tools` node loop with a conditional edge, no `create_react_agent` prebuilt wrapper: (1) `agent` for sensor-driven decisions (state → tool call), (2) `chat_agent` for voice conversations (with memory). Contains the System Prompt that defines decision priorities (emergency stop > long sitting > emotion response > noop). Includes retry + reflection logic: if a tool fails, injects failure context and lets LLM try a different approach. 30s timeout guard. |
| [pc/tools.py](pc/tools.py) | **MCP tool definitions** using LangGraph `@tool` decorator. Defines speech, expression, forward/backward movement, calibrated 90° turns, 180° turn-around, 360° spin, stop/emergency-stop, and a bounded multi-step sequence tool. Hardware tools POST to the Pi with auth headers and preserve its accepted duration and errors. |
| [pc/console.py](pc/console.py) | **Web console API router** (`/app/*`): state, decisions, chat, settings, say, control, simulate, health, logs, report, export. |
| [pc/console_state.py](pc/console_state.py) | **Console state & policy layer:** settings persistence, privacy gates, DND, personas, decision ring buffer, cooldown, effect tracking (D2), emotion/usage history, LLM metrics, log buffer. |
| [pc/static/console.html](pc/static/console.html) | **Single-file dark dashboard UI.** |

#### 3. Voice — `voice/`

| File | Purpose |
|------|---------|
| [voice/stt.py](voice/stt.py) | **Speech-to-Text (Whisper).** Supports 3 recording modes: manual (Enter key), VAD (auto-detect voice via energy threshold), fixed duration. Uses OpenAI Whisper local inference (default: `small` model, ~460MB). |
| [voice/tts.py](voice/tts.py) | **Text-to-Speech.** Hybrid strategy: primary = `edge-tts` (Microsoft Azure cloud, good Chinese quality), fallback = `pyttsx3` (offline). Supports tone settings (normal/friendly/warning). Cross-platform playback (macOS/Windows/Linux). |

#### 4. Communication — `comm/`

| File | Purpose |
|------|---------|
| [comm/auth.py](comm/auth.py) | **Shared-secret authentication.** All POST requests between PC and Pi must carry `X-Pet-Secret` header. Default secret: `desktop-pet-dev-secret-2026` (configurable via `PET_SECRET` env var). |

#### 5. Raspberry Pi — `pi/`

| File | Purpose |
|------|---------|
| [pi/server.py](pi/server.py) | **Pi hardware server (port 8000).** FastAPI app exposing `/speak`, `/move`, `/motion/status`, `/stop`, `/set_expression`, `/warn`, and `/comfort`. Motion commands use a persistent, ACK-verified USB serial link to the ESP32; calibrated turns update heading, while translation is limited by four boot-relative 10-second travel budgets. |
| [pi/voice_loop.py](pi/voice_loop.py) | **Pi voice interaction loop.** Records audio via mic (VAD), resamples it to 16 kHz and high-passes it before uploading the WAV to PC `/transcribe` for Whisper STT, sends text plus its recognized language to PC `/voice` for LLM decision, plays the reply via Pi local `/speak` in the reply's own language. Bilingual throughout: the wake word has English and Chinese aliases and its own canned lines follow the language last heard. Handles echo cancellation (pauses recording during TTS playback). |
| [pi/requirements.txt](pi/requirements.txt) | Pi-specific dependencies (fastapi, uvicorn, edge-tts, pyttsx3, etc.) |

#### 6. Tests & Utilities

| File | Purpose |
|------|---------|
| [test_pi_voice.py](test_pi_voice.py) | **Pi voice test script.** Sends HTTP requests from PC to Pi's `/speak` endpoint to verify TTS works. Tests normal/friendly/warning tones. |
| [tests/test_pi_server.py](tests/test_pi_server.py) | **Pi server unit tests.** Uses FastAPI TestClient to test all Pi endpoints (health, speak, move, stop, expression, warn, comfort). Skips TTS test if espeak-ng not installed. |

---

### Code Execution Flow

#### Flow A: Sensor-Driven Decision (checked on each sensor update, then gated)

```
1. Vision adapter ──POST /vision/upload──→ pc/server.py
2. Pi sensors (legacy emotion/edge/obstacle) ──POST /pi/upload──→ pc/server.py
3. PC screen monitor ──POST /pc/upload──→ pc/server.py
3. pc/server.py: _build_fusion_state()
   → merges Pi + PC data into unified JSON
   → state deduplication (skip if unchanged)
4. pc/server.py: _handle_fusion()
   → decision gate checks signature changes + LLM_MIN_INTERVAL_SECONDS
5. Selected mode:
   → dry_run: print fused input; do not call the LLM
   → preview: one real bound-model call; print explanation + first tool name/args; execute nothing
   → normal: run_agent() → tool execution → tool result/reflection
6. Normal mode only: hardware/voice tools may POST to the Pi
7. Response returned to caller
```

Mode flags apply to the sensor-fusion decision path. If both are true,
`LLM_DRY_RUN` wins. They do not replace or reroute the existing Pi microphone
pipeline.

#### Flow B: Voice Chat (user speaks to robot)

```
1. pi/voice_loop.py on the Raspberry Pi records the utterance (VAD) and posts it to the PC (see Flow C)
   → voice/stt.py: VAD detects speech → records → Whisper STT → text
2. text → pc/agent.py: run_chat(text, history, state)
   → chat_agent with memory (conversation history)
   → LLM understands context → calls tool or chats
   → history auto-trimmed to prevent token overflow
3. reply → voice/tts.py: speak(reply) → edge-tts / pyttsx3
```

#### Flow C: Pi-Side Voice (mic on Pi)

```
1. pi/voice_loop.py: VAD records audio → WAV bytes
2. WAV → base64 → POST PC /transcribe → Whisper STT → text
3. text → POST PC /voice → LLM decision → reply text
4. reply → POST Pi localhost:8000/speak → TTS playback
```

---

### MCP Tool Reference

The LLM outputs exactly one tool call per decision:

| Tool | Description | Implemented By |
|------|-------------|----------------|
| `play_voice(key)` | Play pre-made voice clip (12 categories) | LLM team |
| `robot_speak(text)` | Custom TTS sentence (fallback) | LLM team |
| `noop()` | Do nothing | LLM team |
| `set_expression(type)` | Change screen expression (happy/sad/angry/neutral/tired/warning) | Frontend team |
| `move_forward/backward(duration, speed)` | Translate with bounded duration and speed | Motion team |
| `turn_left/right()` | Calibrated 90° turn at speed 0.8 | Motion team |
| `turn_around(direction)` | Calibrated 180° turn | Motion team |
| `spin(direction)` | Calibrated 360° turn | Motion team |
| `execute_sequence(plan)` | Run an interruptible, bounded multi-step behaviour | LLM + Motion teams |
| `stop_robot()` | Stop movement | Motion team |
| `emergency_stop()` | Emergency halt (edge danger) | Motion team |
| `warn_user(level)` | Screen time warning (low/medium/high) | LLM team |
| `comfort_user(emotion)` | Emotional comfort (sad/stressed) | LLM team |

---

### Web Console

A single-page web dashboard for demoing and operating the pet without touching a terminal. Start the PC server with `python start_pc.py` (or standalone via `python -m uvicorn pc.server:app --host 0.0.0.0 --port 8001`), then open `http://<PC_IP>:8001/app` in a browser. It's a single self-contained HTML page — no install, no build step — styled as a dark dashboard suited for projecting on a screen during demos.

#### Authentication

Read-only `GET` endpoints require no auth, so the dashboard can be viewed freely. Every `POST` endpoint requires an `X-Pet-Secret` header. The first time the page performs a POST action, it pops up a "Pair Device" dialog — enter the same secret configured as `PET_SECRET` in `.env` (default `desktop-pet-dev-secret-2026`). The key is cached in the browser's `localStorage` and attached automatically to every POST after that.

#### Tabs

| Tab | Feature |
|---|---|
| Overview | Status cards + most recent decision (A1) |
| Decisions | Timeline of the last 50 decisions, cooldown-suppressed entries shown grayed out (A2) |
| Chat | Web text chat, sharing memory with voice chat, plus history view / clear / export (B6 / A3) |
| Control | Emergency stop (B2), directional remote with speed slider (B3), manual expression buttons (B4), speak-for-it with 12 presets (B5) |
| Settings | Three privacy gates (B1), sitting thresholds + cooldown (C1), Do Not Disturb mode (C2), persona preset + pet name (C3), TTS voice/rate (B8) |
| Data | Screen usage chart (D1), emotion history curve (A5), reminder response-rate loop (D2), LLM call metrics (F1), LLM daily/weekly report (D3), CSV export (D4) |
| Demo | Simulated state injection (E1), one-click demo script (E3), state-machine visualization (E2) |
| System | One-click health check (A6), log viewer (A7) |

#### Endpoint Summary

All endpoints below are served by `pc/console.py` under `/app/*`. See [docs/console_api.md](docs/console_api.md) for the full contract (request/response schemas, gating semantics, decision record format).

| Method | Path | Purpose | Auth |
|---|---|---|---|
| GET | `/app` | Serve the dashboard HTML | — |
| GET | `/app/state` | Status overview: online flags, gates, DND, fusion state (A1) | — |
| GET | `/app/settings` | Current settings + persona list + DND status | — |
| POST | `/app/settings` | Patch settings (deep merge); `{"dnd_snooze_min": N}` snoozes DND | Secret |
| GET | `/app/decisions?limit=50` | Recent decision records, newest first (A2) | — |
| GET | `/app/chat` | Chat history (shared with voice chat) | — |
| POST | `/app/chat/clear` | Clear chat history | Secret |
| POST | `/app/say` | Speak custom text or a preset voice line (B5) | Secret |
| POST | `/app/control` | Manual move / stop / emergency stop / expression (B2–B4) | Secret |
| POST | `/app/simulate` | Inject a simulated sensor state to trigger a decision (E1) | Secret |
| GET | `/app/emotion/history?hours=24` | Emotion history points (A5) | — |
| GET | `/app/usage` | Screen usage breakdown and timeline (D1) | — |
| GET | `/app/metrics` | LLM call metrics: latency, tokens, failures (F1) | — |
| GET | `/app/effect` | Reminder response-rate stats (D2) | — |
| GET | `/app/logs?limit=200` | Recent server log lines (A7) | — |
| POST | `/app/health/run` | Run health checks: Pi, LLM, TTS, env vars (A6) | Secret |
| POST | `/app/report` | Generate an LLM daily/weekly summary report (D3) | Secret |
| GET | `/app/export/{kind}` | CSV export: `decisions`\|`emotion`\|`usage`\|`chat` (D4) | — |
| POST | `/voice` | Existing endpoint, reused by the web text chat (B6) | Secret |

#### Data & Privacy

Every console statistic lives only in the local `data/` directory (`settings.json`, `*.jsonl`) — already listed in `.gitignore`, so nothing leaves the machine on its own. CSV exports only happen when a user clicks the export button on the page. When the camera gate is off, emotion data is neither sent to the LLM nor written to disk. While Do Not Disturb is active, only the emergency-stop path stays reachable.

#### The Gates Are Real, Not Cosmetic

The three privacy switches on the Settings tab are enforced server-side, not just hidden in the UI: movement is intercepted inside `pc/tools.py` before any motor tool runs, voice is intercepted on the `/voice`, `/transcribe`, and `/speak` playback paths, and the camera gate strips emotion data at the sensor-fusion layer before it ever reaches the LLM.

#### Known Limitations

- **A4** (live camera preview) is waiting on the Vision team's "latest JPEG frame" endpoint.
- **B7** (soft movement boundary) and **F2** (native window shell) are planned for a later batch.
- **C4** (per-app usage categorization policy) is not yet scheduled.

---

### How to Start the Project

#### Prerequisites

- **Python 3.11+** (3.14 also works based on the venv)
- **Git**
- **MiniMax API Key** (for LLM) or another OpenAI-compatible API
- **Raspberry Pi** (optional, for hardware testing)

#### Step 1: Clone the Repository

```bash
git clone https://github.com/papersii/LLM-Pet-Test.git
cd LLM-Pet-Test
```

#### Step 2: Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

> After activation, your terminal prompt should show `(venv)` prefix.

#### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: `langgraph`, `langchain-openai`, `openai`, `fastapi`, `uvicorn`, `edge-tts`, `pyttsx3`, `openai-whisper`, `sounddevice`, `soundfile`, `numpy`, `requests`, `python-dotenv`, `pytest`.

##### macOS FFmpeg dependency (PC speech recognition)

Whisper requires the `ffmpeg` command-line program on the Mac running `pc/server.py`. Install and verify it before testing `/transcribe`:

```bash
brew install ffmpeg
ffmpeg -version
```

If `brew` is unavailable, install Homebrew from <https://brew.sh/> first. Restart `pc/server.py` after installing FFmpeg so the server inherits the updated `PATH`.

##### Raspberry Pi audio dependencies

On Raspberry Pi OS, install the system audio tools and PortAudio first:

```bash
sudo apt update
sudo apt install -y \
  python3-venv python3-dev build-essential \
  portaudio19-dev libportaudio2 \
  alsa-utils espeak-ng mpg123 sox libsox-fmt-all
```

Then, from the repository root, create/activate the Pi virtual environment and install the Pi-specific Python packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pi/requirements.txt
```

These packages provide microphone capture (`sounddevice` + PortAudio), array processing (`numpy`), offline speech (`espeak-ng`), online TTS playback (`edge-tts` + `mpg123`), audio effects (`sox`), and ALSA playback utilities (`aplay`).

##### MAX98357A I2S speaker setup (Raspberry Pi 5)

Power off the Pi before changing the wiring. Connect by pin label, not wire color:

| MAX98357A | Raspberry Pi 5 |
|---|---|
| `VIN` | 5V, physical pin 2 or 4 |
| `GND` | GND, physical pin 6 |
| `BCLK` | GPIO18, physical pin 12 |
| `LRC` / `LRCLK` / `WS` | GPIO19, physical pin 35 |
| `DIN` | GPIO21, physical pin 40 |
| `SPK+` / `SPK-` | Speaker positive/negative terminals |

Never connect `SPK-` to ground. In `/boot/firmware/config.txt`, comment out `dtparam=audio=on` and add:

```ini
dtparam=i2s=on
dtoverlay=max98357a,no-sdmode
```

Reboot, confirm that `aplay -l` lists `MAX98357A`, then make it the default ALSA output in `~/.asoundrc`:

```text
pcm.!default {
    type plug
    slave.pcm "hw:MAX98357A,0"
}

ctl.!default {
    type hw
    card MAX98357A
}
```

Test the default output with `speaker-test -c 2 -t sine -f 440 -l 1`.

#### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```ini
# LLM API (MiniMax via OpenAI-compatible interface)
OPENAI_API_KEY=your_minimax_api_key_here
OPENAI_BASE_URL=https://api.minimaxi.com/v1
OPENAI_MODEL=MiniMax-M2.5-highspeed

# Sensor-fusion LLM mode (dry-run example)
LLM_DRY_RUN=true
LLM_PREVIEW_MODE=false
LLM_MIN_INTERVAL_SECONDS=30

# Vision / fusion intervals
VISION_ANALYSIS_INTERVAL_SECONDS=0.75
VISION_OBSERVATION_WINDOW_SECONDS=5
VISION_UPLOAD_INTERVAL_SECONDS=1
VISION_STALE_AFTER_SECONDS=5
PC_USAGE_UPLOAD_INTERVAL_SECONDS=10
USAGE_STALE_AFTER_SECONDS=15

# Pi hardware server address (used by the PC)
PI_BASE_URL=http://<pi_ip>:8000

# PC LLM server address (required on the Pi)
PC_BASE_URL=http://<pc_ip>:8001

# Shared secret (must match on both PC and Pi)
PET_SECRET=desktop-pet-dev-secret-2026

# Optional: voice recipe (baymax = calm sound-alike, the default; rocky = the previous voice);
# TTS_VOICE, if set, pins one edge-tts voice for every profile, so leave it unset
# unless you really want to override the profile's voice.
TTS_PROFILE=baymax
# TTS_VOICE=

# Optional: Whisper model size (tiny/base/small)
WHISPER_MODEL=small

# Wake-word aliases, comma separated; any of them opens a dialogue
VOICE_WAKE_PREFIX=Pip,皮普

# Pi microphone/VAD settings (EMEET C950 example)
VOICE_SAMPLE_RATE=48000
VOICE_INPUT_DEVICE=1
VAD_ENERGY_THRESHOLD=0.03
```

> **Never commit `.env` to Git** — it's already in `.gitignore`.

#### Step 5: Run the PC Server

```bash
# Option A: One-click complete PC pipeline (four child processes)
python start_pc.py

# Option B: Server only
python pc/server.py
```

The server starts on `http://0.0.0.0:8001` with these endpoints:
- `GET /` — health check
- `POST /vision/upload` — receive a standardized device-independent Vision snapshot
- `POST /pi/upload` — receive Pi sensor data
- `POST /pc/upload` — receive PC screen usage data
- `POST /voice` — voice chat (text → LLM → reply)
- `POST /transcribe` — STT (audio → text)

#### PC-only Vision → fusion dry run (no Raspberry Pi)

The simplest path is one terminal. Child logs are interleaved there, and the
server's `[Fusion]`, `[Decision]`, and `LLM ...` blocks are the lines to watch:

```powershell
# Real LLM selection, but no tool execution and no Pi request
$env:LLM_DRY_RUN="false"
$env:LLM_PREVIEW_MODE="true"
$env:LLM_MIN_INTERVAL_SECONDS="30"
python start_pc.py
```

The original four-terminal layout remains available for component debugging.
Open four PowerShell terminals in the repository root and activate the same
virtual environment in each terminal.

```powershell
# Terminal 1: server; no cloud LLM or hardware calls
$env:LLM_DRY_RUN="true"
$env:LLM_PREVIEW_MODE="false"
$env:LLM_MIN_INTERVAL_SECONDS="30"
$env:VISION_STALE_AFTER_SECONDS="5"
$env:USAGE_STALE_AFTER_SECONDS="15"
python pc/server.py
```

```powershell
# Terminal 2: PC usage monitor
python pc/comm/pc_client.py
```

```powershell
# Terminal 3: PC camera + DeepFace worker
python pc/vision/emotion_detector.py --camera 0 --interval 0.75 --observation-window 5 --output pc/vision/detections.json --latest-output pc/vision/latest_emotion.json
```

```powershell
# Terminal 4: local snapshot adapter
python pc/vision/vision_adapter.py --input pc/vision/latest_emotion.json --server http://localhost:8001 --interval 1
```

The server prints the exact latest-value fusion JSON under
`LLM INPUT (DRY RUN)`. DeepFace analysis and snapshot/upload frequency are
independent from the configurable LLM decision interval.

Mode summary:

- `[[dialogue:continue]]` — the user is expected to reply (question, incomplete story).
- `[[dialogue:end]]` — the request is complete; the voice pipeline won't keep the mic
  hot. The `voice/dialogue.py` helper extracts this marker and signals `pi/voice_loop.py`.

### 4.4 Voice-command parsing

The sensor-decision agent handles both sensor input **and** voice commands. The system
prompt maps short voice commands (Chinese or English) to a single tool:

```
"向前走 / go forward"     → move_forward(2, 0.8)
"停 / stop"               → stop_robot()
"紧急停止 / danger"       → emergency_stop()
"打个招呼 / greet me"     → play_voice("welcome")
"鼓励我 / cheer me up"    → play_voice("encourage")
"笑一个 / be happy"       → set_expression("happy")
not a command / chit-chat → noop()
```

A separate **movement-planning** prompt further refines ambiguous directions:
"go forwards please", "could you spin around?" — they are normalised to the same tool
call.

---

## 5. MCP Tools — Implementation Approach

Pip exposes **13 MCP tools** via LangGraph `@tool` decorators in `pc/tools.py`. Every
tool is a thin Python function that returns a string (success message, `"FAILED: …"`
error, or spoken text). The agent loop interprets the return and decides whether to
loop or finish.

| Tool                                      | Implementation                                                            |
|-------------------------------------------|---------------------------------------------------------------------------|
| `play_voice(key)`                         | Look up the canonical reminder text in `_VOICE_TEXT` / `console_state`    |
| `robot_speak(text, tone)`                 | Custom TTS; returned text is handed to Pi `/speak`                        |
| `noop()`                                  | Pure no-op; used to end the turn without action                           |
| `set_expression(type)`                    | HTTP `POST /set_expression` to Pi; Pi renders emoji on `/dev/fb0`         |
| `move_forward / backward(duration, speed)`| HTTP `POST /move` to Pi → Pi forwards HTTP `POST /move` to ESP32          |
| `turn_left / right(duration, speed)`      | Same as `move_*`, direction = "left" / "right"                           |
| `turn_around(direction, duration, speed)` | Calls `/move` with `direction = left/right` for the duration              |
| `stop_robot()`                            | HTTP `POST /stop {"emergency": false}` → Pi → ESP32                      |
| `emergency_stop()`                        | HTTP `POST /stop {"emergency": true}` → Pi → ESP32; **always** bypasses move gate |
| `warn_user(level)`                        | HTTP `POST /warn` to Pi                                                  |
| `comfort_user(emotion)`                   | HTTP `POST /comfort` to Pi                                               |

### 5.1 Implementation cross-cutting concerns

- **Motion crosses two HTTP hops** — every `move_*` / `turn_*` / `stop_robot` /
  `emergency_stop` tool call goes PC → Pi → ESP32. The PC clamps the parameters,
  ships JSON to the Pi, and the Pi forwards the same JSON (with the same `X-Pet-Secret`
  header) to the ESP32 over LAN HTTP. Both the Pi and the ESP32 re-clamp
  `duration ∈ [0.1, 30]` and `speed ∈ [0, 1]` as a defense-in-depth check, so a
  runaway LLM cannot command unbounded motion even if it bypasses the prompt.
- **Server-side gates** — `console_state.is_move_enabled()` short-circuits every
  `move_*` / `turn_*` tool with `"FAILED: movement disabled by privacy switch"` *at
  the PC*, so the request never leaves the PC. The voice gate blocks `/voice`,
  `/transcribe`, and `/app/say`. The camera gate zeroes `emotion.*` at the fusion
  layer. `stop_robot` and `emergency_stop` always pass through the move gate.
- **Fail-loud contract** — every failure is reported as `"FAILED: <reason>"`. The
  LangGraph loop reads this back, injects it into the prompt as a `ToolMessage`, and
  gives the model one more attempt (up to `LLM_MAX_RETRIES`). If the ESP32 is offline,
  the Pi returns `Pi offline (cannot connect to ESP32_IP)`, which the PC surfaces
  back to the LLM as a recoverable failure.
- **Path capture** — the executed node sequence is returned as `path: ["llm", "tools",
  "llm", "end"]`, which the console renders as a tiny state-machine visualisation on
  the *Demo* tab.

### 5.2 Decision-record schema

Every decision (real or gated) is appended to a 50-entry ring buffer in
`pc/console_state.py` and written to `data/decisions.jsonl`:

```json
{
  "ts": 1755672100.5,
  "tool": "play_voice",
  "args": {"message": "sit_60"},
  "source": "fusion",
  "gated_by": null,
  "path": ["llm", "end"],
  "latency_ms": 612,
  "speak_text": "You've been sitting for an hour. Please take a short break."
}
```

The console's *Decisions* tab shows the latest 50 with `gated_by != null` rendered
greyed-out.

---

## 6. Vision Data Pipeline

The Vision team owns the path from "frame in the camera" to "snapshot in the LLM".
Pip uses **device-independent** snapshots so the PC brain does not care whether the
camera is on the PC or the Pi. Two physical cameras are managed by a deterministic
failover arbiter — exactly one of them is trusted (and running) at any time.

### 6.1 Pipeline

```
   Webcam frame (PC)                    USB camera frame (Pi, standby-gated)
        │                                    │
        ▼                                    ▼
 emotion_detector.py               pi/vision/face_detector.py
   (DeepFace, retinaface)            (same logic, light backend `opencv`,
        │                             2 s/frame, headless, nice -n 10)
        ▼  atomic file write             ▼  atomic file write
 latest_emotion.json               latest_emotion.json (source="pi_camera")
        │  poll every 1 s                │  poll every 2 s
        ▼                                ▼
 vision_adapter.py (PC)            vision_adapter.py (Pi, → PC_BASE_URL)
        │                                │
        └──►  HTTP POST /vision/upload (X-Pet-Secret)  ◄──┘
                        │
                        ▼
        pc/server.py — per-source slots + failover arbiter
        (only the ACTIVE source feeds the fusion; no cross-overwrite)
                        │
                        ▼  (camera gate ⇒ neutral fallback if disabled)
        LangGraph agent input
```

### 6.2 Vision snapshot contract (schema v1)

```json
{
  "schema_version": 1,
  "source": "<camera id>",
  "captured_at": 1755672100.0,
  "sequence": 412,
  "face_detected": true,
  "dominant_emotion": "sad",
  "confidence": 0.83,
  "emotions": { "happy": 4.1, "sad": 83.2, ... },
  "observation_window_s": 5.0,
  "detector_status": "ok",
  "error_message": null
}
```

Four detector statuses gate the LLM cleanly:

| Status           | Meaning                                  | LLM sees                          |
|------------------|------------------------------------------|-----------------------------------|
| `ok`             | Face + emotion detected                  | Real emotion                      |
| `no_face`        | Frame analysed, no face present          | Neutral fallback                  |
| `camera_error`   | Camera unreachable / failed to open      | Neutral fallback                  |
| `detector_error` | DeepFace internal failure                | Neutral fallback                  |

The fallback is `{"emotion": "neutral", "confidence": 0.0, "face_detected": false}`,
which is also what the **camera gate** substitutes when the user has turned the
camera off. The LLM therefore cannot distinguish "no one in the room" from "camera
disabled" — both are treated as "no fresh evidence".

### 6.3 Smoothing

`emotion_detector.py` averages emotion scores over a rolling **five-second window**
(`VISION_OBSERVATION_WINDOW_SECONDS`) to avoid reacting to single unstable frames. A
no-face / error result is published immediately, so the LLM sees state changes
without delay.

### 6.4 Dual-camera failover (autonomous, no LLM)

Pip has two cameras: the **PC camera** (preferred, retinaface backend) and a
**USB camera on the Pi** (search fallback, lightweight `opencv` backend, 2 s/frame).
A deterministic finite-state machine — the **arbiter** in
[pc/camera_failover.py](pc/camera_failover.py) — decides which one is trusted.
The LLM is never involved in switching; this is a discrete supervisory layer below
the cognitive LLM layer, and it doubles as hysteresis against camera flicker.

```mermaid
stateDiagram-v2
    [*] --> PC_CAM
    PC_CAM --> PC_CAM : PC sees a face / t := 0
    PC_CAM --> PI_CAM : t ≥ pc_no_face_seconds (5 s) / t := 0
    PI_CAM --> PI_CAM : Pi sees a face AND t < 30 s
    PI_CAM --> PC_CAM : t ≥ pi_max_dwell_seconds (30 s) / t := 0
    PI_CAM --> PC_CAM : Pi sees nobody AND t ≥ pi_give_up_seconds (5 s) / t := 0
```

- `t` is the FSM's internal timer: in `PC_CAM` it counts seconds since the PC
  camera last saw a face; in `PI_CAM` it counts dwell time (a face on the Pi does
  **not** reset it — the PC camera is always re-tried after the dwell expires).
- A second, independent timer **`t_absent`** counts seconds since *either* camera
  saw a face and is only reset by a real detection — never by a switch. It feeds
  the console's **activity** setting: once `t_absent` crosses the engagement
  threshold (off / 30 / 15 / 5 min), the fused state's decision signature changes
  and the LLM may proactively greet the user (`presence.user_absent_s` in the
  agent prompt).
- **Exactly one camera runs at a time.** Both workers poll
  `GET /vision/active` (unauthenticated GET, ~2 s cadence) and sleep with the
  camera closed while their source is not active. The PC worker fails *open*
  (keeps running if the server is unreachable — it is the preferred source); the
  Pi worker fails *closed* (stays off). The poll doubles as the arbiter's tick,
  so a crashed active camera still hits its give-up edge.
- Snapshots are stored **per source** on the server — the two cameras can never
  overwrite each other; only the active source's slot feeds `_build_fusion_state()`
  and the emotion history.
- The Pi worker runs under `nice -n 10` so DeepFace inference can never starve
  audio playback, and stays completely idle (camera closed, one tiny HTTP poll
  per 2 s) while the PC camera is active.

All thresholds are hot-reloadable from the console **Settings** tab
("Eyes on you" card) — no restart needed.

---

## 7. Web Console

The web console is a **single-file dark dashboard** (`pc/static/console.html`) served
from the PC at `http://<PC_IP>:8001/app`. No CDN, no build step — open it in any
modern browser.

### 7.1 Tabs

| Tab        | Purpose                                                                  |
|------------|--------------------------------------------------------------------------|
| Overview   | Status cards, last decision, gate/DND indicators (A1)                   |
| Decisions  | Timeline of the last 50 decisions, greyed-out = gated (A2)               |
| Chat       | Web text chat that shares memory with voice chat (B6 / A3)               |
| Control    | Emergency stop (B2), directional remote + speed slider (B3), expression buttons (B4), say-for-it (B5) |
| Settings   | Three privacy gates (B1), sit thresholds + cooldown (C1), DND (C2), persona + pet name (C3), TTS voice/rate (B8), dual-camera failover thresholds + activity level |
| Data       | Screen usage chart (D1), emotion curve (A5), reminder response-rate (D2), LLM metrics (F1), LLM report (D3), CSV export (D4) |
| Demo       | Simulated state injection (E1), state-machine visualisation (E2), one-click demo script (E3) |
| System     | Health probe (A6), log viewer (A7)                                       |

### 7.2 Authentication

Read-only `GET` endpoints are open so the dashboard can be viewed freely. Every
`POST` requires the `X-Pet-Secret` header. The first time the page does a write, it
pops up a *Pair Device* dialog; the user enters the secret (default
`desktop-pet-dev-secret-2026`), and the browser caches it in `localStorage` for all
subsequent requests.

### 7.3 Three privacy gates are real, not cosmetic

| Gate              | Where enforced                                                            | Effect when off                                       |
|-------------------|---------------------------------------------------------------------------|-------------------------------------------------------|
| `move_enabled`    | `pc/tools.py` (`_post("/move")` blocked), `/app/control` move blocked    | Robot cannot move; stop / emergency_stop always pass  |
| `voice_enabled`   | `/voice`, `/transcribe`, `/app/say`  → 403                                | Mic / TTS paths disabled                              |
| `camera_enabled`  | `_build_fusion_state()` substitutes neutral emotion before LLM | Camera data never reaches the LLM and never written to disk |

Plus **Do-Not-Disturb** (`dnd_snooze_min`, scheduled daily window, or `until_ts`):
sensor-driven LLM decisions are skipped (still logged as `gated_by="dnd"`); emergency
stop still passes; manual chat / control / say-for-it still work.

---

## 8. Appearance Design (3D-printed chassis)

> 📁 **Placeholder — `docs/3d/` not yet uploaded.** This section will hold STL / STEP
> files and the assembly drawing for the 3D-printed chassis.

The planned chassis is a two-piece shell that mounts:

- a small LCD on the **face** (driven by `/dev/fb0` on the Pi through Pillow →
  RGB565 mmap — see [pi/expression_display.py](pi/expression_display.py));
- a webcam on a **forehead mount** (PC-side today; Pi-side in the next batch);
- a USB microphone behind the **cheek**;
- a MAX98357A + speaker behind the **back**;
- two TT gear motors + a TB6612FNG driver on the **bottom plate**, with a 5 V motor
  supply and 470 µF bulk capacitor;
- a Raspberry Pi on a **mid tray**, plus an **ESP32-DevKitC** on the same tray as the
  dedicated motor controller (running the shipped firmware in `firmware/src/main.cpp`,
  which drives the TB6612FNG over Wi-Fi HTTP).

The face emoji set is the public expression contract:

| Expression | Emoji |
|------------|-------|
| happy      | 😊 |
| sad        | 😢 |
| angry      | 😠 |
| neutral    | 😐 |
| tired      | 😴 |
| warning    | 😨 |

When the 3D files land, this section will link to:

- `docs/3d/chassis_top.stl`
- `docs/3d/chassis_bottom.stl`
- `docs/3d/face_plate.stl`
- `docs/3d/assembly.svg`

---

## 9. How to Run

### 9.1 Prerequisites

- Python 3.11+ (3.14 also works)
- A MiniMax (or other OpenAI-compatible) API key
- Optional: Raspberry Pi 4 / 5 with audio + I²S configured, or an ESP32 + TB6612FNG
- USB webcam (for the vision path)

### 9.2 Install
- `LLM_DRY_RUN=true`: no cloud call; print exact fused input.
- `LLM_DRY_RUN=false`, `LLM_PREVIEW_MODE=true`: one real cloud call; print a
  short observation/selection explanation and the first tool call, but do not
  execute tools or contact Pi.
- Both false: normal LangGraph tool execution. For a quiet companion setup,
  `LLM_MIN_INTERVAL_SECONDS=300` is the recommended starting point.

Existing Vision CLI flags such as `--interval` and `--observation-window`
override their environment defaults. See `.env.example` for all supported
values and the three recommended profiles.

#### Step 6: (Optional) Run on Raspberry Pi

```bash
# On Pi
cd ~/Desktop_Pet
source .venv/bin/activate
python -m pip install -r pi/requirements.txt

# Find the stable ESP32 USB path and put it in the repository-root .env:
ls -l /dev/serial/by-id/
# ESP32_SERIAL_PORT=/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0

python pi/start.py
```

`pi/server.py` keeps that serial port open and uses the firmware's `V1`
request/ACK protocol. Set `MOTION_TURN_90_SECONDS` in `.env` to the measured
time for a 90° turn at speed 0.8 (start with `1.0`). Left/right mean 90°,
turn-around means 180°, and spin means 360°. Rotations update heading but do
not consume the four 10-second translation budgets. Check the live heading,
active motion and budgets without moving the robot:

```bash
curl http://127.0.0.1:8000/motion/status
```

Because this protocol is implemented on both sides, pull the Python changes on
the Pi **and upload the matching firmware to the ESP32** before testing motion.
An old ESP32 image will not return the required `V1` acknowledgements.

Or manually:
```bash
uvicorn pi.server:app --host 0.0.0.0 --port 8000
```

#### Step 7: (Optional) Test Voice

```bash
# Test Pi TTS from PC
python test_pi_voice.py

# Test PC STT standalone
python voice/stt.py vad

```

#### Running Tests

```bash
pytest tests/ -v
```

---

### Project Directory Structure

```
LLM-Pet-Test/
├── start_pc.py                 # PC one-click launcher
├── test_pi_voice.py            # Pi TTS test script
├── requirements.txt            # PC Python dependencies
├── .env                        # API keys (not in git)
├── .gitignore
├── README.md
│
├── pc/                         # PC core code
│   ├── __init__.py
│   ├── server.py               # FastAPI server (port 8001)
│   ├── agent.py                # LangGraph agent + prompts
│   └── tools.py                # MCP tool definitions
│
├── voice/                      # Voice modules
│   ├── __init__.py
│   ├── stt.py                  # Whisper STT
│   ├── tts.py                  # edge-tts / pyttsx3 TTS
│   └── profiles.py             # voice profiles (rocky / baymax)
│
├── comm/                       # Shared utilities
│   ├── __init__.py
│   └── auth.py                 # X-Pet-Secret authentication
│
├── pi/                         # Raspberry Pi code
│   ├── __init__.py
│   ├── server.py               # Pi hardware server (port 8000)
│   ├── start.py                # Pi one-click launcher
│   ├── voice_loop.py           # Pi voice interaction loop
│   └── requirements.txt        # Pi Python dependencies
│
├── tests/                      # Test files
│   └── test_pi_server.py       # Pi server unit tests
│
├── docs/
│   └── setup_guides/           # Setup guides (outdated)
│       ├── vertex_ai_setup_guide.txt
│       └── deploy_to_pi_guide.txt
│
└── venv/                       # Virtual environment (not in git)
```

---

### Notes

- The LLM currently uses **MiniMax** (via OpenAI-compatible API). Previous Vertex AI / Anthropic implementations are deprecated.
- Voice output uses a **hybrid strategy**: `play_voice` for instant pre-made clips, `robot_speak` for custom sentences.
- Chat history is persisted to `chat_history.json` and auto-loaded on server startup.
- All PC ↔ Pi HTTP communication is authenticated via `X-Pet-Secret` header.
- Emotion values follow DeepFace's native 7 classes: `happy / sad / angry / neutral / fear / disgust / surprise` (contract agreed with the Vision team — they send `dominant_emotion` unmapped).
- Motor control endpoints (`/move`, `/stop`) on Pi are currently stubs — Motion team will implement GPIO logic.

---

<a id="中文"></a>

## 中文

### 项目简介

本仓库是桌面宠物机器人（Group 15）的 **LLM 决策模块**，运行在 PC 端。它充当机器人的"大脑"——接收传感器状态数据，通过 LLM 做出决策，输出工具调用来控制机器人的语音、移动和表情。

```
传感器数据（情绪 / 屏幕使用时间 / 边缘检测）
        ↓
   LLM Agent（LangGraph）
        ↓ 工具调用（JSON）
   树莓派（执行硬件动作）
```

---

### 系统架构

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│  PC 端（本仓库）                                                                  │
│                                                                                   │
│  start_pc.py ──┬── pc/server.py  （FastAPI，端口 8001）                           │
│                │       ├── pc/agent.py（LangGraph）                               │
│                │       ├── pc/tools.py（MCP 工具）                                │
│                │       └── pc/console.py + static/console.html（Web 控制台，/app）│
│                ├── pc/comm/pc_client.py（屏幕监控）                               │
│                ├── pc/vision/emotion_detector.py（DeepFace 摄像头循环）           │
│                └── pc/vision/vision_adapter.py（快照 → /vision/upload）           │
│                                                                                   │
└──────────────────────┬────────────────────────────────────────────────────────────┘
                       │ HTTP（带 X-Pet-Secret 认证）
                       ▼
┌─────────────────────────────────────────────────────────┐
│  树莓派                                                 │
│                                                         │
│  pi/start.py ──┬── pi/server.py    （FastAPI，端口 8000）│
│                ├── pi/comm/pi_post.py（传感器推送）      │
│                └── pi/voice_loop.py （麦克风→PC→TTS）    │
└─────────────────────────────────────────────────────────┘
```

---

### 文件说明（按执行顺序）

#### 1. 启动入口

| 文件 | 用途 |
|------|------|
| [start_pc.py](start_pc.py) | **PC 一键启动脚本。** 以 4 个子进程启动 Server、PC usage monitor、DeepFace worker 和 Vision adapter；日志共用一个 Terminal，Ctrl+C 同时停止。 |
| [pi/start.py](pi/start.py) | **Pi 一键启动脚本。** 以子进程方式启动 `pi/server.py`、`pi/comm/pi_post.py` 和 `pi/voice_loop.py`。 |

#### 2. PC 核心模块 — `pc/`

| 文件 | 用途 |
|------|------|
| [pc/server.py](pc/server.py) | **FastAPI 服务器（端口 8001）。** 中枢调度。接收 Pi 传感器数据（`POST /pi/upload`）和 PC 屏幕使用数据（`POST /pc/upload`），融合为统一状态后触发 LangGraph Agent 决策。还提供 `POST /voice`（语音聊天）和 `POST /transcribe`（音频转文字）。对话历史持久化到 `chat_history.json`。 |
| [pc/agent.py](pc/agent.py) | **LangGraph Agent 定义。** 用显式 `StateGraph` 状态机手工搭建两个 Agent（`llm` 节点 ⇄ `tools` 节点循环 + 条件边，不再使用 `create_react_agent` 预制封装）：(1) `agent` 用于传感器驱动决策（状态→工具调用），(2) `chat_agent` 用于语音对话（带记忆）。包含 System Prompt，定义决策优先级（紧急停止 > 久坐提醒 > 情绪响应 > 不动作）。内置反思重试逻辑：工具失败后注入失败信息让 LLM 换策略。30 秒超时保护。 |
| [pc/tools.py](pc/tools.py) | **MCP 工具定义**，使用 LangGraph `@tool` 装饰器。除语音、表情和基础移动工具外，还提供 90° 左右转、180° `turn_around`、360° `spin` 与安全的 `execute_sequence` 多步骤动作。硬件工具通过 HTTP POST 发送到 Pi 并携带认证头。 |
| [pc/console.py](pc/console.py) | **Web 控制台 API 路由**（`/app/*`）：状态、决策、聊天、设置、语音播报、控制、模拟注入、健康自检、日志、报告、导出。 |
| [pc/console_state.py](pc/console_state.py) | **控制台状态与策略层：** 设置持久化、隐私门控、勿扰模式、人格预设、决策环形缓冲、冷却、效果追踪（D2）、情绪/使用历史、LLM 指标、日志缓冲。 |
| [pc/static/console.html](pc/static/console.html) | **单文件深色仪表盘 UI。** |

#### 3. 语音模块 — `voice/`

| 文件 | 用途 |
|------|------|
| [voice/stt.py](voice/stt.py) | **语音转文字（Whisper）。** 支持 3 种录音模式：手动（回车控制）、VAD（基于能量阈值自动检测语音）、固定时长。使用 OpenAI Whisper 本地推理（默认 `small` 模型，约 460MB）。 |
| [voice/tts.py](voice/tts.py) | **文字转语音。** 混合策略：优先 `edge-tts`（微软 Azure 云端合成，中文效果好），降级到 `pyttsx3`（离线）。支持语气设置（普通/友好/警告）。跨平台播放（macOS/Windows/Linux）。 |

#### 4. 通信模块 — `comm/`

| 文件 | 用途 |
|------|------|
| [comm/auth.py](comm/auth.py) | **共享密钥认证。** PC 和 Pi 之间的所有 POST 请求必须携带 `X-Pet-Secret` 请求头。默认密钥：`desktop-pet-dev-secret-2026`（可通过 `PET_SECRET` 环境变量配置）。 |

#### 5. 树莓派模块 — `pi/`

| 文件 | 用途 |
|------|------|
| [pi/server.py](pi/server.py) | **Pi 硬件服务器（端口 8000）。** FastAPI 应用，暴露 `/speak`、`/move`、`/stop`、`/motion/status`、表情与提醒端点；电机命令通过持久 USB 串口和 ACK 协议发送给 ESP32。 |
| [pi/voice_loop.py](pi/voice_loop.py) | **Pi 语音交互循环。** 麦克风录音（VAD），重采样到 16 kHz 并做高通滤波后，发送 WAV 到 PC `/transcribe` 做 Whisper STT，把文字连同识别出的语言发送到 PC `/voice` 做 LLM 决策，通过 Pi 本地 `/speak` 用回复自身的语言播放。全程中英双语：唤醒词有中英两个别名，循环自己的固定话术也跟随最近听到的语言。处理回声消除（TTS 播放时暂停录音）。 |
| [pi/requirements.txt](pi/requirements.txt) | Pi 端 Python 依赖（fastapi、uvicorn、edge-tts、pyttsx3 等）。 |

#### 6. 测试与工具

| 文件 | 用途 |
|------|------|
| [test_pi_voice.py](test_pi_voice.py) | **Pi 语音测试脚本。** 从 PC 发送 HTTP 请求到 Pi 的 `/speak` 端点，验证 TTS 是否正常工作。测试普通/友好/警告三种语气。 |
| [tests/test_pi_server.py](tests/test_pi_server.py) | **Pi 服务器单元测试。** 使用 FastAPI TestClient 测试所有 Pi 端点（健康检查、语音、移动、停止、表情、警告、安抚）。未安装 espeak-ng 时跳过 TTS 测试。 |

---

### 代码执行流程

#### 流程 A：传感器驱动决策（每次上传检查，再经 decision gate）

```
1. Pi 传感器（情绪/边缘/障碍物）──POST /pi/upload──→ pc/server.py
2. PC 屏幕监控                    ──POST /pc/upload──→ pc/server.py
3. pc/server.py: _build_fusion_state()
   → 将 Pi + PC 数据融合为统一 JSON
   → 状态去重（未变化则跳过）
4. pc/server.py: _handle_fusion()
   → decision gate 检查状态签名变化和 LLM_MIN_INTERVAL_SECONDS
5. 根据 mode 分流：
   → dry_run：只打印 fusion input，不调用 LLM
   → preview：真实调用一次绑定 tool schema 的 LLM，打印观测/选择说明和首个 tool call
   → normal：run_agent() → 工具执行 → tool result / reflection
6. 只有 normal mode 可能向 Pi 发送硬件或语音请求
7. 返回响应给调用方
```

这两个 mode flag 只影响传感器 fusion 决策路径。如果两者同时为 `true`，
`LLM_DRY_RUN` 优先；Pi microphone 原有链路不会被替换或改道。

#### 流程 B：语音聊天（用户对机器人说话）

```
1. 树莓派上的 pi/voice_loop.py 录音（VAD）并上传到 PC（见流程 C）
   → voice/stt.py: VAD 检测语音 → 录音 → Whisper STT → 文字
2. 文字 → pc/agent.py: run_chat(text, history, state)
   → chat_agent 带记忆（对话历史）
   → LLM 理解上下文 → 调用工具或闲聊
   → 历史自动截断防止 token 超限
3. 回复 → voice/tts.py: speak(reply) → edge-tts / pyttsx3
```

#### 流程 C：Pi 端语音（Pi 麦克风）

```
1. pi/voice_loop.py: VAD 录音 → WAV 字节
2. WAV → base64 → POST PC /transcribe → Whisper STT → 文字
3. 文字 → POST PC /voice → LLM 决策 → 回复文字
4. 回复 → POST Pi localhost:8000/speak → TTS 播放
```

---

### MCP 工具参考

LLM 每次决策输出恰好一个工具调用：

| 工具 | 说明 | 实现方 |
|------|------|--------|
| `play_voice(key)` | 播放预设语音片段（12 种类别） | LLM 组 |
| `robot_speak(text)` | 自定义 TTS 句子（兜底方案） | LLM 组 |
| `noop()` | 不执行任何操作 | LLM 组 |
| `set_expression(type)` | 切换屏幕表情（happy/sad/angry/neutral/tired/warning） | Frontend 组 |
| `move_forward/backward(duration, speed)` | 移动机器人 | Motion 组 |
| `turn_left/right()` | 按校准值旋转 90° | Motion 组 |
| `turn_around(direction)` / `spin(direction)` | 原地旋转 180° / 360° | Motion 组 |
| `execute_sequence(actions, ...)` | 顺序执行多步骤动作；持续检查停止和边缘危险 | LLM + Motion 组 |
| `stop_robot()` | 停止移动 | Motion 组 |
| `emergency_stop()` | 紧急停止（边缘危险） | Motion 组 |
| `warn_user(level)` | 屏幕时间警告（low/medium/high） | LLM 组 |
| `comfort_user(emotion)` | 情绪安抚（sad/stressed） | LLM 组 |

---

### Web 控制台

无需安装任何东西，浏览器打开即可用的深色仪表盘，用于演示和操作桌宠。启动 PC 服务器（`python start_pc.py`，或单独运行 `python -m uvicorn pc.server:app --host 0.0.0.0 --port 8001`），然后浏览器打开 `http://<PC_IP>:8001/app` 即可。单文件页面，无需安装、无需构建，深色仪表盘风格适合投屏演示。

#### 认证方式

`GET` 只读接口全部免密，便于自由查看演示；所有 `POST` 请求都必须携带 `X-Pet-Secret` 请求头。页面首次触发 POST 操作时会弹出"设备配对"对话框，输入与 `.env` 中 `PET_SECRET` 一致的密钥（默认 `desktop-pet-dev-secret-2026`），密钥会存入浏览器 `localStorage`，之后的 POST 请求自动携带。

#### 八个 Tab

| Tab | 功能 |
|---|---|
| 总览 | 状态卡片 + 最近一条决策（A1） |
| 决策流水 | 最近 50 条决策时间线，冷却拦截的记录灰显（A2） |
| 聊天 | 网页文字聊天，与语音聊天共享记忆，支持历史查看/清空/导出（B6 / A3） |
| 控制 | 紧急停止（B2）、遥控方向盘 + 速度滑块（B3）、手动表情按钮（B4）、替它说话 + 12 个预设（B5） |
| 设置 | 隐私三开关（B1）、久坐阈值 + 冷却时间（C1）、勿扰模式（C2）、人格预设 + 宠物名（C3）、TTS 音色/语速（B8） |
| 数据 | 屏幕使用图表（D1）、情绪历史曲线（A5）、提醒响应率闭环（D2）、LLM 调用指标（F1）、LLM 日报/周报（D3）、CSV 导出（D4） |
| 演示 | 模拟状态注入（E1）、一键演示脚本（E3）、状态机可视化（E2） |
| 系统 | 一键健康自检（A6）、日志查看（A7） |

#### 端点简表

以下端点均由 `pc/console.py` 提供，挂载在 `/app/*` 下。完整契约（请求/响应结构、门控语义、决策记录格式）见 [docs/console_api.md](docs/console_api.md)。

| 方法 | 路径 | 用途 | 认证 |
|---|---|---|---|
| GET | `/app` | 返回仪表盘 HTML 页面 | 无 |
| GET | `/app/state` | 状态总览：在线标志、门控、DND、融合状态（A1） | 无 |
| GET | `/app/settings` | 当前设置 + 人格列表 + DND 状态 | 无 |
| POST | `/app/settings` | 设置增量补丁（深合并）；`{"dnd_snooze_min": N}` 表示勿扰 N 分钟 | 密钥 |
| GET | `/app/decisions?limit=50` | 最近决策记录，新的在前（A2） | 无 |
| GET | `/app/chat` | 聊天历史（与语音聊天共享） | 无 |
| POST | `/app/chat/clear` | 清空聊天历史 | 密钥 |
| POST | `/app/say` | 朗读自定义文本或播放预设语音（B5） | 密钥 |
| POST | `/app/control` | 手动移动/停止/紧急停止/表情（B2–B4） | 密钥 |
| POST | `/app/simulate` | 注入模拟传感器状态以触发一次决策（E1） | 密钥 |
| GET | `/app/emotion/history?hours=24` | 情绪历史数据点（A5） | 无 |
| GET | `/app/usage` | 屏幕使用分布与时间线（D1） | 无 |
| GET | `/app/metrics` | LLM 调用指标：延迟、token、失败次数（F1） | 无 |
| GET | `/app/effect` | 提醒响应率统计（D2） | 无 |
| GET | `/app/logs?limit=200` | 最近服务器日志（A7） | 无 |
| POST | `/app/health/run` | 一键健康自检：Pi、LLM、TTS、环境变量（A6） | 密钥 |
| POST | `/app/report` | 生成 LLM 日报/周报总结（D3） | 密钥 |
| GET | `/app/export/{kind}` | CSV 导出：`decisions`\|`emotion`\|`usage`\|`chat`（D4） | 无 |
| POST | `/voice` | 既有端点，网页文字聊天复用（B6） | 密钥 |

#### 数据与隐私

所有统计数据仅存本地 `data/` 目录（`settings.json`、`*.jsonl`），已在 `.gitignore` 中排除，不会自动上传到任何地方。CSV 导出必须由用户在页面上手动点击才会触发。关闭摄像头开关后，情绪数据既不会进入 LLM，也不会落盘。勿扰模式生效期间，仅保留紧急停止这一条路径可用。

#### 门控是服务器端真实拦截，不是界面摆设

设置页的三个隐私开关不只是 UI 上的样子——移动指令在 `pc/tools.py` 里被服务器端拦截（工具真正执行前）；语音在 `/voice`、`/transcribe`、`/speak` 播报路径上被拦截；摄像头开关在传感器融合层把情绪数据剥离，根本不会喂给 LLM。

#### 已知边界

- **A4**（相机实时预览）等待 Vision 组提供"最新一帧 JPEG"接口。
- **B7**（区域软件限位）与 **F2**（原生窗口壳）安排在后续批次。
- **C4**（应用分类策略）尚未排期。

---

### 如何启动项目

#### 前置条件

- **Python 3.11+**（3.14 也可用）
- **Git**
- **MiniMax API Key**（或其他 OpenAI 兼容 API）
- **树莓派**（可选，用于硬件测试）

#### 第一步：克隆仓库

```bash
git clone https://github.com/papersii/LLM-Pet-Test.git
cd LLM-Pet-Test
```

#### 第二步：创建虚拟环境

**Windows：**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux：**
```bash
python3 -m venv venv
source venv/bin/activate
```

> 激活后，终端提示符前会显示 `(venv)` 前缀。

#### 第三步：安装依赖

```bash
pip install -r requirements.txt
```

将安装以下包：`langgraph`、`langchain-openai`、`openai`、`fastapi`、`uvicorn`、`edge-tts`、`pyttsx3`、`openai-whisper`、`sounddevice`、`soundfile`、`numpy`、`requests`、`python-dotenv`、`pytest`。

##### macOS FFmpeg 依赖（PC 语音识别）

Whisper 需要在运行 `pc/server.py` 的 Mac 上使用 `ffmpeg` 命令。测试 `/transcribe` 前先安装并验证：

```bash
brew install ffmpeg
ffmpeg -version
```

如果没有 `brew`，请先从 <https://brew.sh/> 安装 Homebrew。安装 FFmpeg 后必须重启 `pc/server.py`，让服务器获得更新后的 `PATH`。

##### 树莓派音频依赖

在 Raspberry Pi OS 上，先安装系统音频工具和 PortAudio：

```bash
sudo apt update
sudo apt install -y \
  python3-venv python3-dev build-essential \
  portaudio19-dev libportaudio2 \
  alsa-utils espeak-ng mpg123 sox libsox-fmt-all
```

然后在仓库根目录创建并激活 Pi 端虚拟环境，再安装 Pi 专用 Python 依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pi/requirements.txt
```

这些依赖分别提供麦克风录音（`sounddevice` + PortAudio）、数组处理（`numpy`）、离线语音（`espeak-ng`）、在线 TTS 播放（`edge-tts` + `mpg123`）、音频效果（`sox`）以及 ALSA 播放工具（`aplay`）。

##### MAX98357A I2S 喇叭配置（Raspberry Pi 5）

改动接线前先关闭 Pi 电源。必须根据针脚标签接线，不要只看线的颜色：

| MAX98357A | Raspberry Pi 5 |
|---|---|
| `VIN` | 5V，物理针脚 2 或 4 |
| `GND` | GND，物理针脚 6 |
| `BCLK` | GPIO18，物理针脚 12 |
| `LRC` / `LRCLK` / `WS` | GPIO19，物理针脚 35 |
| `DIN` | GPIO21，物理针脚 40 |
| `SPK+` / `SPK-` | 喇叭正极/负极 |

不要把 `SPK-` 接到 GND。在 `/boot/firmware/config.txt` 中注释掉 `dtparam=audio=on`，然后加入：

```ini
dtparam=i2s=on
dtoverlay=max98357a,no-sdmode
```

重启后用 `aplay -l` 确认出现 `MAX98357A`，再在 `~/.asoundrc` 中将其设为默认 ALSA 输出：

```text
pcm.!default {
    type plug
    slave.pcm "hw:MAX98357A,0"
}

ctl.!default {
    type hw
    card MAX98357A
}
```

使用 `speaker-test -c 2 -t sine -f 440 -l 1` 测试默认输出。

#### 第四步：配置环境变量

在项目根目录创建 `.env` 文件：

```ini
# LLM API（MiniMax，通过 OpenAI 兼容接口）
OPENAI_API_KEY=你的 MiniMax API Key
OPENAI_BASE_URL=https://api.minimaxi.com/v1
OPENAI_MODEL=MiniMax-M2.5-highspeed

# 传感器 fusion 的 LLM mode（以 dry-run 为例）
LLM_DRY_RUN=true
LLM_PREVIEW_MODE=false
LLM_MIN_INTERVAL_SECONDS=30

# Vision / fusion 更新与过期参数
VISION_ANALYSIS_INTERVAL_SECONDS=0.75
VISION_OBSERVATION_WINDOW_SECONDS=5
VISION_UPLOAD_INTERVAL_SECONDS=1
VISION_STALE_AFTER_SECONDS=5
PC_USAGE_UPLOAD_INTERVAL_SECONDS=10
USAGE_STALE_AFTER_SECONDS=15

# Pi 硬件服务器地址（PC 使用）
PI_BASE_URL=http://<树莓派IP>:8000

# PC LLM 服务器地址（Pi 必填）
PC_BASE_URL=http://<PC的IP>:8001

# 共享密钥（PC 和 Pi 必须一致）
PET_SECRET=desktop-pet-dev-secret-2026

# 可选：音色配置（baymax = 平静缓慢的"大白"风格，默认；rocky = 之前的音色）；
# 设置了 TTS_VOICE 会覆盖所有配置的音色，除非确实要强制指定，否则留空。
TTS_PROFILE=baymax
# TTS_VOICE=

# 可选：Whisper 模型大小（tiny/base/small）
WHISPER_MODEL=small

# 唤醒词别名，逗号分隔；说出任意一个都会开启对话
VOICE_WAKE_PREFIX=Pip,皮普

# Pi 麦克风/VAD 设置（EMEET C950 示例）
VOICE_SAMPLE_RATE=48000
VOICE_INPUT_DEVICE=1
VAD_ENERGY_THRESHOLD=0.03
```

> **绝对不要将 `.env` 提交到 Git** — 已在 `.gitignore` 中排除。

#### 第五步：启动 PC 服务器

```bash
# 方式 A：一键启动完整 PC 链路（4 个子进程）
python start_pc.py

# 方式 B：仅启动服务器
python pc/server.py
```

服务器启动后监听 `http://0.0.0.0:8001`，提供以下端点：
- `GET /` — 健康检查
- `POST /pi/upload` — 接收 Pi 传感器数据
- `POST /pc/upload` — 接收 PC 屏幕使用数据
- `POST /voice` — 语音聊天（文字 → LLM → 回复）
- `POST /transcribe` — 语音识别（音频 → 文字）

PC-only Preview 可以只用一个 PowerShell Terminal：

```powershell
$env:LLM_DRY_RUN="false"
$env:LLM_PREVIEW_MODE="true"
$env:LLM_MIN_INTERVAL_SECONDS="30"
python start_pc.py
```

四个子进程的日志会显示在同一个 Terminal。主要看 Server 打印的 `[Fusion]`、
`[Decision]`、`LLM PREVIEW INPUT` 和 `LLM PREVIEW OUTPUT`。Preview 会调用真实
LLM 选 tool，并在同一次响应里说明它看到的状态和选择原因，但不执行
tool、不请求 Pi。如果供应商未返回文字，日志会将本地生成的说明标为 `fallback`。

三种配置的含义：

- `LLM_DRY_RUN=true`：不调用 LLM，只看完整 fusion input。
- Dry-run 为 false、`LLM_PREVIEW_MODE=true`：调用真实 LLM 一次，查看观测说明和 tool call。
- 两者都为 false：正常 LLM + tools；陪伴工作模式建议从
  `LLM_MIN_INTERVAL_SECONDS=300` 开始。

现有 Vision CLI 参数（如 `--interval`、`--observation-window`）会覆盖环境变量默认值。
完整参数和 dry-run / preview / normal 三套推荐配置见 `.env.example`。

#### 第六步：（可选）在树莓派上运行

```bash
pip install -r pi/requirements.txt   # includes deepface + opencv-python-headless
python pi/start.py                   # five child processes (incl. failover vision worker)
# 在 Pi 上
cd ~/Desktop_Pet
source .venv/bin/activate
python -m pip install -r pi/requirements.txt

# 查找 ESP32 的稳定 USB 路径，并将它写入项目根目录的 .env：
ls -l /dev/serial/by-id/
# ESP32_SERIAL_PORT=/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0

python pi/start.py
```

`pi/requirements.txt` now pulls in **DeepFace + TensorFlow** for the failover search
camera. On 64-bit Raspberry Pi OS, if pip cannot find a matching TensorFlow wheel,
install `tensorflow-aarch64` (or the piwheels build for your OS) first, then re-run
the requirements install. The Pi vision worker stays fully idle until the PC
arbiter switches to `pi_camera`, so this heavyweight stack costs nothing while
the PC camera is the active source.

`pi/server.py` 会持续占用这一个串口，并通过固件的 `V1` 请求/ACK 协议控制
ESP32。在 `.env` 中把 `MOTION_TURN_90_SECONDS` 设置为小车以 0.8 速度准确
转动 90° 所需的实测秒数（可先用 `1.0`）。左/右转固定表示 90°，转身表示
180°，转一圈表示 360°；原地旋转会更新朝向，但不消耗四个空间方向各 10 秒
的平移配额。下面的只读接口不会让电机运动，可查看实时朝向、动作和配额：

```bash
curl http://127.0.0.1:8000/motion/status
```

这次协议同时修改了 Pi 和 ESP32 两端，因此测试运动前既要在 Pi 上拉取最新
Python 代码，也要把匹配的新固件重新烧录到 ESP32。ESP32 如果仍运行旧固件，
就不会返回 Pi 所等待的 `V1` ACK。

或手动启动：
```bash
uvicorn pi.server:app --host 0.0.0.0 --port 8000
```

#### 第七步：（可选）测试语音

```bash
# 从 PC 测试 Pi TTS
python test_pi_voice.py

# 测试 PC 端 STT
python voice/stt.py vad

```

#### 运行测试

```bash
pytest tests/ -v
```

---

### 项目目录结构

```
LLM-Pet-Test/
├── start_pc.py                 # PC 一键启动脚本
├── test_pi_voice.py            # Pi TTS 测试脚本
├── requirements.txt            # PC Python 依赖
├── .env                        # API 密钥（不在 Git 中）
├── .gitignore
├── README.md
│
├── pc/                             PC core — LLM brain
│   ├── server.py                   FastAPI :8001 (fusion + LangGraph + console)
│   ├── agent.py                    Two LangGraph StateGraphs + system prompts
│   ├── tools.py                    13 MCP tools (@tool decorated)
│   ├── console.py                  Web console API router (/app/*)
│   ├── console_state.py            Settings, gates, DND, ring buffer, metrics
│   ├── camera_failover.py          Dual-camera arbiter FSM (no LLM involved)
│   ├── comm/pc_client.py           Screen-usage monitor → /pc/upload
│   ├── vision/                     Camera, DeepFace, snapshot adapter
│   └── static/console.html         Single-file dashboard
│
├── voice/                          Speech I/O
│   ├── stt.py                      Whisper STT (manual / VAD / fixed)
│   ├── tts.py                      edge-tts (primary) + pyttsx3 (fallback)
│   ├── dialogue.py                 [[dialogue:continue|end]] marker extraction
│   └── pet_speaker.py              Pre-made voice library (legacy hybrid)
├── pc/                         # PC 核心代码
│   ├── __init__.py
│   ├── server.py               # FastAPI 服务器（端口 8001）
│   ├── agent.py                # LangGraph Agent + Prompt
│   └── tools.py                # MCP 工具定义
│
├── voice/                      # 语音模块
│   ├── __init__.py
│   ├── stt.py                  # Whisper 语音识别
│   ├── tts.py                  # edge-tts / pyttsx3 语音合成
│   └── profiles.py             # 音色配置（rocky / baymax）
│
├── comm/                           Shared utilities
│   ├── auth.py                     X-Pet-Secret shared-secret auth
│   ├── expressions.py              Shared expression name Literal
│   └── vision_state.py             Vision snapshot schema v1 + writer
│
├── pi/                             Raspberry Pi tier
│   ├── server.py                   FastAPI :8000 hardware executor
│   ├── start.py                    Pi one-click launcher (5 child processes)
│   ├── voice_loop.py               Pi mic → PC /transcribe → /voice
│   ├── expression_display.py       Pillow → RGB565 → /dev/fb0
│   ├── vision/face_detector.py     Standby-gated lightweight DeepFace worker
│   └── comm/pi_post.py             Legacy sensor uploader
├── comm/                       # 共享工具
│   ├── __init__.py
│   └── auth.py                 # X-Pet-Secret 认证
│
├── pi/                         # 树莓派代码
│   ├── __init__.py
│   ├── server.py               # Pi 硬件服务器（端口 8000）
│   ├── start.py                # Pi 一键启动脚本
│   ├── voice_loop.py           # Pi 语音交互循环
│   └── requirements.txt        # Pi Python 依赖
│
├── tests/                      # 测试文件
│   └── test_pi_server.py       # Pi 服务器单元测试
│
├── docs/
│   └── setup_guides/           # 配置指南（已过时）
│       ├── vertex_ai_setup_guide.txt
│       └── deploy_to_pi_guide.txt
│
└── venv/                       # 虚拟环境（不在 Git 中）
```

---

### 备注

- LLM 目前使用 **MiniMax**（通过 OpenAI 兼容接口）。之前的 Vertex AI / Anthropic 实现已弃用。
- 语音输出采用**混合策略**：`play_voice` 用于即时播放预设语音，`robot_speak` 用于自定义句子。
- 对话历史持久化到 `chat_history.json`，服务器启动时自动加载。
- PC 与 Pi 之间所有 HTTP 通信均通过 `X-Pet-Secret` 请求头认证。
- 情绪值采用 DeepFace 原生 7 类：`happy / sad / angry / neutral / fear / disgust / surprise`（与 Vision 组约定的契约——他们直接发 `dominant_emotion`，不做映射）。
- Pi 上的电机控制端点（`/move`、`/stop`）目前为桩代码，Motion 组将实现 GPIO 逻辑。
