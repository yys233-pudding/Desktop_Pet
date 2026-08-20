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
┌─────────────────────────────────────────────────────────┐
│  PC (this repo)                                         │
│                                                         │
│  start_pc.py ──┬── pc/server.py  (FastAPI, port 8001)  │
│                ├── pc/comm/pc_client.py (screen monitor)│
│                ├── pc/vision/emotion_detector.py         │
│                └── pc/vision/vision_adapter.py           │
│                                                         │
│  server.py → pc/agent.py (LangGraph) → pc/tools.py    │
│                                                         │
│  voice_loop.py  (standalone voice mode, optional)       │
└──────────────────────┬──────────────────────────────────┘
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
| [pc/tools.py](pc/tools.py) | **MCP tool definitions** using LangGraph `@tool` decorator. Defines all tools the LLM can call: `play_voice` (12 pre-made voice categories), `robot_speak` (custom TTS fallback), `noop`, `set_expression`, `move_forward/backward`, `turn_left/right`, `stop_robot`, `emergency_stop`, `warn_user`, `comfort_user`. Hardware tools POST to Pi's endpoints with auth headers. |

#### 3. Voice — `voice/`

| File | Purpose |
|------|---------|
| [voice/stt.py](voice/stt.py) | **Speech-to-Text (Whisper).** Supports 3 recording modes: manual (Enter key), VAD (auto-detect voice via energy threshold), fixed duration. Uses OpenAI Whisper local inference (default: `base` model, ~140MB). |
| [voice/tts.py](voice/tts.py) | **Text-to-Speech.** Hybrid strategy: primary = `edge-tts` (Microsoft Azure cloud, good Chinese quality), fallback = `pyttsx3` (offline). Supports tone settings (normal/friendly/warning). Cross-platform playback (macOS/Windows/Linux). |
| [voice/pet_speaker.py](voice/pet_speaker.py) | **Pet voice output (legacy hybrid).** Two paths: (1) `play_library(key)` — plays pre-generated WAV files on Pi via SSH (rocky voice, instant), (2) `rocky_speak(text)` — real-time rocky-tts generation on Mac, SCP to Pi, Bluetooth playback. Used for the rocky voice character. |

#### 4. Communication — `comm/`

| File | Purpose |
|------|---------|
| [comm/auth.py](comm/auth.py) | **Shared-secret authentication.** All POST requests between PC and Pi must carry `X-Pet-Secret` header. Default secret: `desktop-pet-dev-secret-2026` (configurable via `PET_SECRET` env var). |

#### 5. Raspberry Pi — `pi/`

| File | Purpose |
|------|---------|
| [pi/server.py](pi/server.py) | **Pi hardware server (port 8000).** FastAPI app exposing endpoints: `/speak` (TTS via edge-tts with sox robot voice effects, fallback to espeak-ng), `/move`, `/stop`, `/set_expression`, `/warn`, `/comfort`. Motor/GPIO control is TODO (currently returns success stubs). |
| [pi/voice_loop.py](pi/voice_loop.py) | **Pi voice interaction loop.** Records audio via mic (VAD), sends WAV to PC `/transcribe` for Whisper STT, sends text to PC `/voice` for LLM decision, plays reply via Pi local `/speak`. Handles echo cancellation (pauses recording during TTS playback). |
| [pi/requirements.txt](pi/requirements.txt) | Pi-specific dependencies (fastapi, uvicorn, edge-tts, pyttsx3, etc.) |

#### 6. Tests & Utilities

| File | Purpose |
|------|---------|
| [test_pi_voice.py](test_pi_voice.py) | **Pi voice test script.** Sends HTTP requests from PC to Pi's `/speak` endpoint to verify TTS works. Tests normal/friendly/warning tones. |
| [tests/test_pi_server.py](tests/test_pi_server.py) | **Pi server unit tests.** Uses FastAPI TestClient to test all Pi endpoints (health, speak, move, stop, expression, warn, comfort). Skips TTS test if espeak-ng not installed. |
| [voice_loop.py](voice_loop.py) | **PC standalone voice mode.** Alternative to the embedded voice loop in `pc/server.py`. Can run independently, communicates with server via HTTP (`POST /voice`). Supports manual and VAD modes. |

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
1. voice_loop.py (embedded in server startup OR standalone)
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
| `move_forward/backward(duration, speed)` | Move robot | Motion team |
| `turn_left/right(duration, speed)` | Turn robot | Motion team |
| `stop_robot()` | Stop movement | Motion team |
| `emergency_stop()` | Emergency halt (edge danger) | Motion team |
| `warn_user(level)` | Screen time warning (low/medium/high) | LLM team |
| `comfort_user(emotion)` | Emotional comfort (sad/stressed) | LLM team |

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

This installs: `langgraph`, `langchain-openai`, `openai`, `anthropic`, `fastapi`, `uvicorn`, `edge-tts`, `pyttsx3`, `openai-whisper`, `sounddevice`, `soundfile`, `numpy`, `requests`, `python-dotenv`, `tenacity`, `pytest`.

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

# Optional: TTS voice
TTS_VOICE=zh-CN-XiaoxiaoNeural

# Optional: Whisper model size (tiny/base/small)
WHISPER_MODEL=base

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
cd ~/pet_pi
pip install -r pi/requirements.txt
python pi/start.py
```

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

# Test standalone voice loop
python voice_loop.py --vad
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
├── voice_loop.py               # PC standalone voice mode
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
│   └── pet_speaker.py          # Rocky voice (legacy)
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
┌─────────────────────────────────────────────────────────┐
│  PC 端（本仓库）                                         │
│                                                         │
│  start_pc.py ──┬── pc/server.py  （FastAPI，端口 8001）  │
│                ├── pc/comm/pc_client.py（屏幕监控）      │
│                ├── pc/vision/emotion_detector.py         │
│                └── pc/vision/vision_adapter.py           │
│                                                         │
│  server.py → pc/agent.py（LangGraph）→ pc/tools.py     │
│                                                         │
│  voice_loop.py  （独立语音模式，可选）                    │
└──────────────────────┬──────────────────────────────────┘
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
| [pc/tools.py](pc/tools.py) | **MCP 工具定义**，使用 LangGraph `@tool` 装饰器。定义 LLM 可调用的所有工具：`play_voice`（12 种预设语音类别）、`robot_speak`（自定义 TTS 兜底）、`noop`、`set_expression`、`move_forward/backward`、`turn_left/right`、`stop_robot`、`emergency_stop`、`warn_user`、`comfort_user`。硬件工具通过 HTTP POST 发送到 Pi 并携带认证头。 |

#### 3. 语音模块 — `voice/`

| 文件 | 用途 |
|------|------|
| [voice/stt.py](voice/stt.py) | **语音转文字（Whisper）。** 支持 3 种录音模式：手动（回车控制）、VAD（基于能量阈值自动检测语音）、固定时长。使用 OpenAI Whisper 本地推理（默认 `base` 模型，约 140MB）。 |
| [voice/tts.py](voice/tts.py) | **文字转语音。** 混合策略：优先 `edge-tts`（微软 Azure 云端合成，中文效果好），降级到 `pyttsx3`（离线）。支持语气设置（普通/友好/警告）。跨平台播放（macOS/Windows/Linux）。 |
| [voice/pet_speaker.py](voice/pet_speaker.py) | **桌宠语音输出（rocky 音色）。** 两条路径：(1) `play_library(key)` 通过 SSH 播放 Pi 上预生成的 WAV 文件（rocky 音色，秒播），(2) `rocky_speak(text)` 在 Mac 上用 rocky-tts 实时生成，SCP 传到 Pi 蓝牙播放。 |

#### 4. 通信模块 — `comm/`

| 文件 | 用途 |
|------|------|
| [comm/auth.py](comm/auth.py) | **共享密钥认证。** PC 和 Pi 之间的所有 POST 请求必须携带 `X-Pet-Secret` 请求头。默认密钥：`desktop-pet-dev-secret-2026`（可通过 `PET_SECRET` 环境变量配置）。 |

#### 5. 树莓派模块 — `pi/`

| 文件 | 用途 |
|------|------|
| [pi/server.py](pi/server.py) | **Pi 硬件服务器（端口 8000）。** FastAPI 应用，暴露端点：`/speak`（TTS，优先 edge-tts + sox 机器人音效，降级到 espeak-ng）、`/move`、`/stop`、`/set_expression`、`/warn`、`/comfort`。电机/GPIO 控制为 TODO（目前返回成功桩）。 |
| [pi/voice_loop.py](pi/voice_loop.py) | **Pi 语音交互循环。** 麦克风录音（VAD），发送 WAV 到 PC `/transcribe` 做 Whisper STT，发送文字到 PC `/voice` 做 LLM 决策，通过 Pi 本地 `/speak` 播放回复。处理回声消除（TTS 播放时暂停录音）。 |
| [pi/requirements.txt](pi/requirements.txt) | Pi 端 Python 依赖（fastapi、uvicorn、edge-tts、pyttsx3 等）。 |

#### 6. 测试与工具

| 文件 | 用途 |
|------|------|
| [test_pi_voice.py](test_pi_voice.py) | **Pi 语音测试脚本。** 从 PC 发送 HTTP 请求到 Pi 的 `/speak` 端点，验证 TTS 是否正常工作。测试普通/友好/警告三种语气。 |
| [tests/test_pi_server.py](tests/test_pi_server.py) | **Pi 服务器单元测试。** 使用 FastAPI TestClient 测试所有 Pi 端点（健康检查、语音、移动、停止、表情、警告、安抚）。未安装 espeak-ng 时跳过 TTS 测试。 |
| [voice_loop.py](voice_loop.py) | **PC 独立语音模式。** `pc/server.py` 内嵌语音循环的替代方案。可独立运行，通过 HTTP（`POST /voice`）与服务器通信。支持手动和 VAD 模式。 |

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
1. voice_loop.py（服务器内嵌启动 或 独立运行）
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
| `turn_left/right(duration, speed)` | 旋转机器人 | Motion 组 |
| `stop_robot()` | 停止移动 | Motion 组 |
| `emergency_stop()` | 紧急停止（边缘危险） | Motion 组 |
| `warn_user(level)` | 屏幕时间警告（low/medium/high） | LLM 组 |
| `comfort_user(emotion)` | 情绪安抚（sad/stressed） | LLM 组 |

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

将安装以下包：`langgraph`、`langchain-openai`、`openai`、`anthropic`、`fastapi`、`uvicorn`、`edge-tts`、`pyttsx3`、`openai-whisper`、`sounddevice`、`soundfile`、`numpy`、`requests`、`python-dotenv`、`tenacity`、`pytest`。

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

# 可选：TTS 语音音色
TTS_VOICE=zh-CN-XiaoxiaoNeural

# 可选：Whisper 模型大小（tiny/base/small）
WHISPER_MODEL=base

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
# 在 Pi 上
cd ~/pet_pi
pip install -r pi/requirements.txt
python pi/start.py
```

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

# 测试独立语音循环
python voice_loop.py --vad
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
├── voice_loop.py               # PC 独立语音模式
├── test_pi_voice.py            # Pi TTS 测试脚本
├── requirements.txt            # PC Python 依赖
├── .env                        # API 密钥（不在 Git 中）
├── .gitignore
├── README.md
│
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
│   └── pet_speaker.py          # Rocky 音色语音（旧版）
│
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
