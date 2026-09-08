# Pip — Aware Desktop Companion 🐾

**Course:** Cyber-Physical Systems (CPS), Semester 2
**Group:** 15
**Project Codename:** **Pip**
**Tagline:** A small wheel-based robot that watches how long you sit, reads your face,
and reacts — using an LLM as its brain.

---

## 1. Why Pip?

Long screen hours and silent stress accumulation are two of the most common side
effects of modern desk work. Pip is a **physical** companion that lives next to your
monitor:

- It **sees** your face through a camera and detects emotions via DeepFace.
- It **tracks** how long you have been glued to the screen.
- A **LangGraph LLM agent** on the PC decides *what to do* — speak, change expression,
  roll forward a little, or stop urgently.
- It **talks** through a speaker with a custom voice-profile TTS
  (`baymax` / `rocky`), **moves** with two gear motors inside a configurable
  rectangular desk boundary, and **shows** one large emoji on a screen on its
  back.

Pip is the integration project of the CPS course at TUM. It crosses four sub-teams:

| Sub-team       | Responsibility                                  | Key artefacts                          |
|----------------|-------------------------------------------------|----------------------------------------|
| Backend team   | FastAPI servers, PC↔Pi↔ESP32 transport, auth, data fusion, `comm/*` shared utilities | `pc/server.py`, `pi/server.py`, `comm/auth.py`, `comm/vision_state.py` |
| LLM team       | Decision logic, prompts, MCP tools, web console, voice I/O (STT/TTS), multi-step sequence executor | `pc/agent.py`, `pc/tools.py`, `pc/sequence.py`, `pc/console*`, `voice/` |
| Vision team    | Camera, face & emotion, snapshot contract, dual-camera failover | `pc/vision/`, `pi/vision/`, `pc/camera_failover.py` |
| Motion team    | Motors, firmware, hardware safety              | `firmware/`, `pi/server.py` motion stub |

This README is the single entry point for evaluators and future maintainers.

---

## 2. Distributed Hardware Architecture

Pip is a **three-tier cyber-physical system**: a PC "brain", a Raspberry Pi
"body and senses" that also acts as the HTTP gateway to the motors, and an ESP32
low-level "motor controller". All three nodes speak HTTP over the local Wi-Fi network.

```mermaid
flowchart LR
    subgraph USER["👤 User / Desktop"]
        Monitor["Monitor + keyboard / mouse"]
        Pet["🐾 Pip chassis<br/>(3D printed)<br/>"]
    end

    subgraph PC["💻 PC Tier (LLM brain)"]
        Webcam["Webcam<br/>(USB, on PC)"]
        Screen["PC screen usage monitor"]
        Brain["FastAPI :8001<br/>fusion · LangGraph agent<br/>13 MCP tools"]
        Console["Web console<br/>/app"]
    end

    subgraph PI["🍓 Raspberry Pi Tier (gateway: senses + actuators)"]
        MicPi["USB mic<br/>(VAD)"]
        PiCam["USB camera<br/>(lightweight DeepFace,<br/>standby-gated)"]
        FaceScreen["Frame buffer<br/>(emoji)"]
        I2S["MAX98357A<br/>I²S amp + speaker"]
        PiServer["FastAPI :8000<br/>/move · /stop · /speak<br/>/set_expression · /warn · /comfort<br/>/motion/status · /motion/config<br/>(forwards /move · /stop to ESP32)"]
        VoiceLib["pi/voices/<br/>pre-rendered clip library"]
    end

    subgraph ESP["⚙ ESP32 Tier (motor node)"]
        ESP32["ESP32 + Wi-Fi HTTP server :80<br/>TB6612FNG<br/>2× TT motors<br/>rectangular desk boundary<br/>(firmware complete)"]
    end

    Webcam -- "POST /vision/upload (1 s)" --> Brain
    PiCam -- "POST /vision/upload (2 s)" --> Brain
    PiCam -. "poll GET /vision/active (2 s)<br/>standby until arbiter switches" .-> Brain
    Webcam -. "poll GET /vision/active" .-> Brain
    Screen -- "POST /pc/upload" --> Brain
    Console -- "GET/POST /app/*" --> Brain

    MicPi -- "WAV bytes" --> PiServer
    PiServer -- "edge-tts + sox /<br/>espeak-ng / voice library" --> I2S
    PiServer -- "mmap /dev/fb0" --> FaceScreen
    VoiceLib -. "pre-rendered clip" .-> PiServer

    Brain -- "POST /move · /stop<br/>X-Pet-Secret" --> PiServer
    PiServer -- "POST /move · /stop<br/>X-Pet-Secret<br/>(LAN HTTP)" --> ESP32

    ESP32 -. "PWM + direction<br/>(GPIO 13/14/25-27/32-33)" .-> Pet
```

**Why three tiers?**

- **PC** has the GPU/CPU budget for LLM inference and DeepFace. It owns the *decision*.
  It speaks only to the Pi — the PC never talks to the ESP32 directly.
- **Raspberry Pi** is the cyber-physical gateway. It owns the *I/O* that is tightly
  coupled to the chassis (mic, speaker, framebuffer), and it forwards motor commands
  over HTTP to the ESP32.
- **ESP32** is the dedicated *motor controller*. Its firmware is **complete and
  shipped** ([firmware/src/main.cpp](firmware/src/main.cpp)) — a real-time Wi-Fi HTTP
  server (`POST /move`, `POST /stop`, `GET /`) driving a TB6612FNG, with `X-Pet-Secret`
  auth, clamped parameters (`duration ∈ [0.1, 30]`, `speed ∈ [0, 1]`), a time-bound
  motion watchdog, and a serial CLI fallback for bench testing. The Pi's `/move` and
  `/stop` endpoints (currently stubs in [pi/server.py:284-294](pi/server.py#L284-L294))
  are the integration point that translates an HTTP request from the PC into an HTTP
  request to the ESP32.

### 2.1 Why distribute it this way? Engineering benefits

Splitting the system across three physical nodes was not just for cleanliness — it
buys us four concrete advantages that a monolithic design would not:

- **Easy hardware replacement** — every tier sits behind a tiny HTTP contract, so any
  node can be swapped without rewriting the others. Pull a broken Pi and drop in a
  fresh one: nothing on the PC changes. Replace the ESP32 with a different motor
  controller (a `pca9685` + Pi-GPIO stack, an STM32, even another Pi) and the contract
  it must satisfy is just `POST /move` and `POST /stop` with the right JSON. During
  the project we even kept the ESP32 optional — without it the Pi simply returns the
  success stub and the rest of the system keeps running.

- **Convenient architecture design** — each tier owns one responsibility and one
  responsibility only: PC = *decide*, Pi = *sense + drive I/O + gateway*, ESP32 =
  *move the wheels*. When we drew the Mermaid diagram, the boundaries were obvious
  before we wrote a line of code, which made it easy to divide work among the four
  sub-teams (LLM / Vision / Motion / Voice) without stepping on each other.

- **Decoupling** — the PC has no idea which motor driver is on the desk, and the
  ESP32 has no idea what an LLM is. That decoupling is what makes the demo robust:
  we can pause any tier (e.g. `LLM_DRY_RUN=true` skips the LLM entirely; unplugging
  the webcam zeroes the emotion stream at the fusion layer; DND silences the whole
  sensor path) without the others noticing. Each tier can also be developed and
  unit-tested in isolation — `tests/test_pi_server.py` exercises the Pi with
  FastAPI's `TestClient`, and the ESP32 firmware can be bench-tested over serial
  with no PC or Pi present at all.

- **Cost & fault isolation** — a $5 ESP32 absorbs all the real-time motor concerns
  (PWM, watchdog, low-level safety), so the more expensive Pi is freed to handle
  audio and framebuffer work, and the PC is not blocked by either. If the ESP32
  crashes, only motion stops — voice, vision, and the LLM continue to function.
  This matches a classic CPS pattern: each tier fails locally rather than dragging
  the whole system down.

### 2.2 Communication contracts

| Direction           | Transport                  | Auth header              | Payload                                  |
|---------------------|----------------------------|--------------------------|-----------------------------------------|
| Camera → PC         | HTTP `POST /vision/upload` | `X-Pet-Secret`           | Vision snapshot (schema v1, see §6)     |
| Cam workers → PC    | HTTP `GET /vision/active`  | — (open GET, 2 s poll)   | Failover arbiter: which camera may run  |
| PC monitor → PC     | HTTP `POST /pc/upload`     | `X-Pet-Secret`           | Foreground app, continuous time         |
| Pi legacy → PC      | HTTP `POST /pi/upload`     | `X-Pet-Secret`           | Edge / obstacle / legacy emotion        |
| Pi mic → PC         | HTTP `POST /transcribe`    | `X-Pet-Secret`           | Base64 WAV                              |
| Pi mic → PC         | HTTP `POST /voice`         | `X-Pet-Secret`           | Text + history                          |
| PC → Pi             | HTTP `POST /move`, `/stop`, `/set_expression`, `/speak`, `/warn`, `/comfort`, `/motion/config` | `X-Pet-Secret` | JSON tool args |
| Pi → ESP32          | HTTP `POST /move`, `/stop` (LAN) | `X-Pet-Secret`       | `{direction, duration, speed}` and `{emergency}` — Pi forwards motion commands to ESP32 over LAN |
| Browser → PC        | HTTP `GET/POST /app/*`     | `X-Pet-Secret` (POST only) | Console commands                    |

The PC only ever talks to the Pi. Motor commands flow **PC → Pi → ESP32** in two HTTP
hops; the PC never addresses the ESP32 directly. All `POST` requests are gated by the
shared secret (default `desktop-pet-dev-secret-2026`, rotatable via `PET_SECRET`).
`GET /` on both the Pi (`:8000`) and the ESP32 (`:80`) is open for liveness probes.

> The Pi also exposes `/motion/status` (read-only, returns simulated world position +
> edge distance) and `/motion/config` (configures the rectangular desk boundary that
> the ESP32 enforces). The PC's `/app/motion/status` and the *Data* tab surface them
> for the demo.

### 2.3 Hardware Bill of Materials

| Tier  | Component                              | Role                                | Notes                                     |
|-------|----------------------------------------|-------------------------------------|-------------------------------------------|
| PC    | Any developer laptop / desktop          | LLM brain, DeepFace, Whisper STT    | Python 3.11+, ~140 MB Whisper base model |
| Pi    | Raspberry Pi 5 8GB / 16GB                    | Body host (audio, screen, GPIO)     | Raspberry Pi OS Lite, I²S enabled          |
| Pi    | MAX98357A I²S amplifier + speaker       | Voice output                        | `dtoverlay=max98357a,no-sdmode`           |
| Pi    | USB webcam **or** Pi Camera            | Failover search camera (vision)       | Lightweight DeepFace on the Pi, standby-gated by the arbiter (§6.4) |
| Pi    | EMEET C950 (or any USB mic)             | Voice input                        | VAD via energy threshold                  |
| ESP32 | ESP32-DevKitC                           | Motor controller (firmware complete) | Arduino framework, PlatformIO, runs its own HTTP server on port 80 |
| Motor | 2× TT 3-6 V gear motors (≈150 mA idle) | Differential drive                 | Wheels on opposite sides                  |
| Motor | **TB6612FNG** dual H-bridge             | Motor driver                       | External regulated **5 V** supply on `VM`; never ESP32 3V3 |
| Display | Small LCD / SPI panel → `/dev/fb0`    | Emoji face                         | Rendered by Pillow → RGB565 mmap           |
| Power | 5 V regulated buck (≥ 1 A) for motors   | Motor supply                       | Place 470 µF bulk cap across `VM`/`GND`   |
| Power | USB-C 5 V for Pi / ESP32                | Logic supply                       | Keep motor and logic grounds tied         |

> See [firmware/README.md](firmware/README.md) for the full TB6612FNG pin map and bench
> test commands.

---

## 3. Backend Framework Design

### 3.1 Process layout

The PC tier launches **four** cooperating processes via `start_pc.py`. Their logs share
one terminal so a developer can watch the whole pipeline at once.

```
┌──────────────────────────────── PC processes ───────────────────────────────┐
│                                                                              │
│  pc/server.py          FastAPI :8001  ──── fusion + LLM agent + /app console │
│       ▲                                                                      │
│       │ HTTP (X-Pet-Secret)                                                  │
│       │                                                                      │
│  pc/comm/pc_client.py       ──► POST /pc/upload   (every 10 s)            │
│  pc/vision/emotion_detector  ──► latest_emotion.json (atomic snapshot)      │
│  pc/vision/vision_adapter    ──► POST /vision/upload (every 1 s)           │
│  pc/sequence.py (in-process) ── bounded background sequence executor       │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────-┘
                                       │  HTTP (X-Pet-Secret)
                                       ▼
┌──────────────────────────── Raspberry Pi processes ─────────────────────────┐
│                                                                              │
│  pi/server.py           FastAPI :8000  ── /move · /stop · /speak · ...      │
│                                           │                                  │
│                                           │ /move · /stop forwarded over    │
│                                           │ LAN HTTP to the ESP32           │
│                                           ▼                                  │
│  pi/comm/pi_post.py                   ── POST /pi/upload (legacy sensors)   │
│  pi/voice_loop.py                     ── mic → PC /transcribe → /voice      │
│  pi/vision/face_detector.py           ── lightweight DeepFace (2 s/frame), │
│                                          standby-gated, `nice -n 10`        │
│  pc/vision/vision_adapter.py          ── Pi snapshot → POST /vision/upload  │
│                                          (every 2 s, to PC_BASE_URL)        │
│  pi/voices/                           ── pre-rendered clip library          │
│                                          (manifest.json gated)              │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────-┘
                                       │  HTTP (X-Pet-Secret, LAN)
                                       ▼
┌────────────────────────────── ESP32 firmware (complete) ────────────────────┐
│                                                                              │
│  firmware/src/main.cpp    Wi-Fi HTTP server :80  ── /move · /stop · /       │
│                                              ── drives TB6612FNG,           │
│                                              ── watchdog: motion deadline   │
│                                              ── simulated rectangular       │
│                                                 desk boundary, edge clamp   │
│                                              ── serial CLI fallback         │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────-┘
```

The PC only ever talks to the Pi. The Pi translates a motion tool call into an HTTP
request to the ESP32, which actually drives the motors. The ESP32 firmware is
production-grade — see [firmware/src/main.cpp](firmware/src/main.cpp) for the full
HTTP server, TB6612FNG driver, watchdog, rectangular desk boundary, and serial
bench-test interface.

### 3.2 Data transmission patterns

Pip uses **three** transmission patterns depending on latency and direction:

| Pattern   | Direction           | Used by                                            | Why                                          |
|-----------|---------------------|----------------------------------------------------|----------------------------------------------|
| **Push**  | Sensor → PC         | `pc_client`, `vision_adapter`, `pi_post`          | Sensors own the clock; PC is a sink          |
| **Pull**  | Browser → PC        | Console `/app/*` 2-second polling + manual POSTs  | Browser-friendly, idempotent, easy to debug  |
| **RPC**   | PC → Pi, Pi → ESP32 | Tool execution (`/move`, `/speak`, `/set_expression`, ...) | Synchronous request/response with timeout, two-hop for motion |

All HTTP bodies are JSON. All numbers are SI units (seconds, meters, 0..1 normalised
speed). All timestamps are Unix epoch seconds. The shared secret is the only auth
mechanism today; production hardening would add TLS and per-device tokens.

### 3.3 Module dependency direction

```
                    ┌────────── pc/console.py ──────────┐
                    │                                  │
                    ▼                                  ▼
  pc/server.py ────► pc/agent.py ────► pc/tools.py ────► comm/auth.py
       │                  │                                  ▲
       │                  │                                  │
       │                  ▼                                  │
       │             voice/dialogue.py                       │
       │                  │                                  │
       │                  ▼                                  │
       │             voice/tts.py (speak)                   │
       │                                                     │
       ├──────────► pc/console_state.py (settings, gates)    │
       │                                                     │
       ├──────────► pc/camera_failover.py (camera arbiter)   │
       │                                                     │
       ├──────────► pc/vision/*  ◄──── comm/vision_state.py ─┘
       │
       └──────────► comm/expressions.py
```

`comm/*` has **no** upward dependency — it is shared by PC, Pi, and the Vision team.
`pc/console_state.py` deliberately avoids importing `pc/*` so it can be loaded by both
the server and the console router without cycles.

---

## 4. LLM Logic Design

Pip uses **two** LangGraph agents, both hand-built as explicit `StateGraph` state
machines (no `create_react_agent` prebuilt wrapper). They share the MCP tool layer
but follow different graphs.

### 4.1 State machine — sensor-decision agent

```mermaid
stateDiagram-v2
    [*] --> BuildFusion
    BuildFusion --> DecisionGate : /fusion JSON
    DecisionGate --> GatedOut : [unchanged<br/>or cooldown] /log skip
    DecisionGate --> Prompt : [fresh sig<br/>cd ok] /build prompt
    GatedOut --> [*]
    Prompt --> LLM : /prompt + state
    LLM --> Tools : [has tools]/run tools
    LLM --> Done : [no tools] /record
    Tools --> LLM : [FAILED<br/>retry>0]/retry
    Tools --> Done : [retry out<br/>or OK] /record
    Done --> [*]
```

**Why a state machine and not a single prompt?** It gives us:

1. **Decision gating** before the LLM — cheap pre-filter on signature change and
   `LLM_MIN_INTERVAL_SECONDS`. Suppressed entries are logged (greyed out in the
   console) without spending a token.
2. **Reflection** — when a tool returns `"FAILED: ..."`, the next loop iteration
   re-enters the `LLM` node with the failure in context. Bounded by
   `LLM_MAX_RETRIES` (default 3).
3. **Timeout containment** — the whole graph is wrapped in a `ThreadPoolExecutor`
   future with `LLM_AGENT_TIMEOUT_SECONDS` (default 30 s).
4. **Auditability** — the executed node sequence (`path`) is recorded in the decision
   ring buffer so demos can show *what the agent actually did*.

### 4.2 Sensor-decision priority

The system prompt encodes a **strict priority list** (highest first), so the agent is
deterministic regardless of phrasing:

| # | Trigger                                          | Tool                          |
|---|--------------------------------------------------|-------------------------------|
| 1 | `robot.edge_danger == true`                      | `emergency_stop()`            |
| 2 | `continuous_time > T_URGENT` (90 min default)    | `play_voice("sit_90")`        |
| 3 | `continuous_time > T_FIRM`   (60 min default)    | `play_voice("sit_60")`        |
| 4 | `emotion == "sad"`                               | `play_voice("comfort_sad")`   |
| 5 | `emotion == "fear"` / `"angry"`                  | `play_voice("comfort_stress")`|
| 6 | `continuous_time > T_GENTLE` (30 min default)    | `play_voice("sit_30")`        |
| 7 | `emotion == "happy"`                             | `play_voice("happy_hi")`      |
| 8 | `user_absent_s ≥ engagement_threshold_s`         | `play_voice("welcome")` — proactive check-in after a long absence |
| 9 | otherwise                                        | `noop()`                      |

`safety first` is the cardinal rule: `emergency_stop` overrides every other signal,
including Do-Not-Disturb.

### 4.3 State machine — chat agent

```mermaid
stateDiagram-v2
    [*] --> Trim
    Trim --> LLM : [has hist] /trim
    LLM --> Tools : [has tools] /run tools
    LLM --> Speak : [no tools] /reply
    Tools --> LLM : [FAILED<br/>retry>0] /retry
    Tools --> Speak : [retry out<br/>or OK] /reply
    Speak --> [*]
```

The chat agent shares the same tool layer but **also** carries conversation memory.
`pc/server.py` keeps a single `chat_history` list that the text-chat tab, the
web-console chat, and the Pi-side voice loop all read from and append to. Trim logic
in `pc/agent.py` keeps the prompt inside the model context.

Each final assistant message ends with exactly one machine-readable marker:

- `[[dialogue:continue]]` — the user is expected to reply (question, incomplete story).
- `[[dialogue:end]]` — the request is complete; the voice pipeline won't keep the mic
  hot. The `voice/dialogue.py` helper extracts this marker and signals `pi/voice_loop.py`.

### 4.4 Multi-step behaviour (sequence executor)

For requests that need several actions in a row — *dance*, *patrol*, *celebrate* —
the chat agent calls the `execute_sequence` tool exactly once with an ordered
`actions` list. `pc/sequence.py` then runs the steps on a dedicated background
thread, sleeping between motion steps for the duration the ESP32 reported,
checking the abort event and edge-danger sensor throughout, and posting
optional `pre_speak` / `post_speak` sentences to the Pi's `/speak` endpoint.

- Up to `SEQUENCE_MAX_STEPS` (default 8) steps, terminated after
  `SEQUENCE_TIMEOUT_SECONDS` (default 90).
- Allowed step tools: `set_expression`, `move_*`, `turn_*`, `spin`, `stop_robot`,
  `play_voice`, `robot_speak`. Each step carries `on_error` (`abort` default,
  or `continue`).
- A running sequence **owns** motion: the sensor path skips new decisions while
  one is active, ordinary chat is locked, but a clear stop / emergency-stop
  voice command bypasses both the LLM and the chat path and stops the robot
  immediately.
- The console exposes the live sequence through `/app/state` and aborts via
  `POST /app/sequence/abort`.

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

Pip exposes **15 tools** via LangGraph `@tool` decorators in `pc/tools.py`. Every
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
| `turn_left / right()`                     | Calibrated 90° turn at the fixed turn speed                              |
| `turn_around(direction)`                  | Calibrated 180° turn                                                       |
| `spin(direction)`                         | Calibrated 360° turn                                                       |
| `stop_robot()`                            | HTTP `POST /stop {"emergency": false}` → Pi → ESP32                      |
| `emergency_stop()`                        | HTTP `POST /stop {"emergency": true}` → Pi → ESP32; **always** bypasses move gate |
| `warn_user(level)`                        | HTTP `POST /warn` to Pi                                                  |
| `comfort_user(emotion)`                   | HTTP `POST /comfort` to Pi                                               |
| `execute_sequence(actions, ...)`          | Validate and run a bounded multi-step routine in `pc/sequence.py` (chat path only) |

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
| Overview   | Status cards, last decision, gate/DND indicators (A1); live sequence status, motion position (mm) and edge distances |
| Decisions  | Timeline of the last 50 decisions, greyed-out = gated (A2)               |
| Chat       | Web text chat that shares memory with voice chat (B6 / A3)               |
| Control    | Emergency stop (B2), directional remote + speed slider (B3), expression buttons (B4), say-for-it (B5), abort-sequence button (active when a sequence is running) |
| Settings   | Three privacy gates (B1), sit thresholds + cooldown (C1), DND (C2), persona + pet name (C3), TTS voice/rate (B8), dual-camera failover thresholds + activity level |
| Data       | Screen usage chart (D1), emotion curve (A5), reminder response-rate (D2), LLM metrics (F1), LLM report (D3), CSV export (D4) |
| Demo       | Simulated state injection (E1), state-machine visualisation (E2), one-click demo script (E3) |
| System     | Health probe (A6), log viewer (A7), on-demand health check (`POST /app/health/run`) |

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

### 7.4 Voice pipeline — profiles, library, language

Speech I/O is layered so the same recipes (neural voice, pacing, sox chain,
espeak-ng fallback) are used both for live synthesis and for the pre-rendered
clip library.

- **Voice profiles** (`voice/profiles.py`, selected via `TTS_PROFILE`):
  - **`baymax`** *(default)* — calm, slow, warm sound-alike of Baymax: Andrew
    neural voice, rate −32/−30/−24 % per tone, light reverb and bass, low-pass
    roll-off. Chinese replies speak through `en-US-AndrewMultilingualNeural` so
    the character voice is preserved across languages.
  - **`rocky`** — the project's first voice: Guy neural voice, pitch-up +
    chorus + reverb chain, espeak-ng fallback at 130–175 wpm.
- **Voice library** (`pi/voices/manifest.json`, built with
  `scripts/build_voice_library.py`): each `play_voice` key can have a
  pre-rendered WAV. The Pi plays the clip only when the request's `voice_key`
  matches and the recorded text, tone, and active profile all match the
  manifest. Mismatches fall back to live synthesis without surfacing a
  warning — the dashboard just keeps talking.
- **Language inference** (`voice/dialogue.py`): the PC sends the recognised
  language on `/voice` and `/speak`; the Pi re-derives it from the text if the
  hint is missing or unknown, so an older Pi client still gets a voice that
  can pronounce the reply.
- **Console voice / rate overrides** (B8 in *Settings*): per-request overrides
  beat the active profile, but an English-only voice override is rejected for
  a Chinese reply so the speaker never reads Mandarin in an English voice.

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

```bash
python -m venv venv
source venv/bin/activate          # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env              # then fill in your key
```

### 9.3 Run on the PC

```bash
# Option A — one-click: server + PC monitor + DeepFace + Vision adapter
python start_pc.py

# Option B — PC server only
python pc/server.py
```

Then open `http://localhost:8001/app` in a browser.

### 9.4 Run on the Raspberry Pi

```bash
pip install -r pi/requirements.txt   # includes deepface + opencv-python-headless
python pi/start.py                   # five child processes (incl. failover vision worker)
```

`pi/requirements.txt` now pulls in **DeepFace + TensorFlow** for the failover search
camera. On 64-bit Raspberry Pi OS, if pip cannot find a matching TensorFlow wheel,
install `tensorflow-aarch64` (or the piwheels build for your OS) first, then re-run
the requirements install. The Pi vision worker stays fully idle until the PC
arbiter switches to `pi_camera`, so this heavyweight stack costs nothing while
the PC camera is the active source.

Once the Pi server is up, set `ESP32_BASE_URL=http://<esp32-ip>:80` in the Pi's
environment so its `/move` and `/stop` endpoints forward motor commands to the ESP32
over LAN HTTP. Without this, the Pi's `/move` and `/stop` return success but no
wheels turn — that is the integration point left for the deployment step.

### 9.5 Flash the ESP32 firmware (motor controller)

The ESP32 firmware is **complete** — it boots into a Wi-Fi HTTP server on port 80 that
accepts `POST /move`, `POST /stop`, and `GET /`, with `X-Pet-Secret` auth and a serial
CLI fallback for bench testing. Flash it once and the Pi's `/move` and `/stop` endpoints
forward commands to it over LAN HTTP.

```bash
cp firmware/src/secrets.h.example firmware/src/secrets.h   # edit SSID / password / secret
cd firmware
pio run --target upload
pio device monitor
```

Bench-test commands over serial (115200 baud, with the wheels off the desk):

```
f 0.35 1.0    # forward, 35% PWM, 1 second
b 0.35 1.0    # backward
l 0.35 0.6    # rotate left
r 0.35 0.6    # rotate right
s             # stop
e             # emergency stop
```

### 9.6 Tests

```bash
pytest tests/ -v
```

### 9.7 Developer scripts

```bash
# Build the offline voice library (one clip per play_voice key, current profile)
python scripts/build_voice_library.py --profile baymax --tone friendly

# Compare voice profiles / neural voices without leaving the desk
python scripts/preview_voice.py --profile baymax --text "Welcome back!"

# Sanity-check STT end-to-end (synthesise → transcribe → assert)
python scripts/check_stt.py

# Walk the dual-camera arbiter through every transition on a live PC
python scripts/demo_failover.py
```

---

## 10. Project Structure

```
Desktop_Pet/
├── start_pc.py                     PC one-click launcher (4 child processes)
├── voice_loop.py                   Standalone PC voice loop (optional)
├── test_pi_voice.py                Smoke test for Pi TTS
├── requirements.txt                PC dependencies
├── .env.example                    Configuration template
│
├── pc/                             PC core — LLM brain
│   ├── server.py                   FastAPI :8001 (fusion + LangGraph + console)
│   ├── agent.py                    Two LangGraph StateGraphs + system prompts
│   ├── tools.py                    15 MCP tools (@tool decorated)
│   ├── sequence.py                 Background multi-step sequence executor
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
│   ├── dialogue.py                 [[dialogue:continue|end]] markers + language
│   ├── profiles.py                 TTS voice profiles (baymax / rocky)
│   └── audio.py                    Low-pass / resample helpers (PC-side)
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
│   ├── comm/pi_post.py             Legacy sensor uploader
│   ├── motion_serial.py            ESP32 serial bridge (boundary + position)
│   └── voices/                     Pre-rendered clip library (manifest.json)
│
├── scripts/                        Operator / developer tooling
│   ├── build_voice_library.py      Render every play_voice key → WAV + manifest
│   ├── preview_voice.py            Synthesize side-by-side profile previews
│   ├── check_stt.py                Synthesize test audio → Whisper accuracy check
│   └── demo_failover.py            Walk the dual-camera arbiter through every edge
│
├── firmware/                       ESP32 drop-in motor node
│   ├── platformio.ini              PlatformIO config (esp32dev, Arduino)
│   └── src/main.cpp                TB6612FNG driver + /move /stop + desk boundary
│
├── tests/                          Pytest suite (gating, agent, server, ...)
│
├── docs/
│   ├── technical_report.md         Full technical report (this document's pair)
│   ├── console_api.md              Web console API contract
│   ├── design_kit/                 UX brief + chosen direction
│   └── CPS_Group_15_presentation.pptx   Final presentation slides (demo video embedded)
│
├── video/
│   └── CPS_Group_15_demo.mp4       Demo video (3 min, 960×544 H.264)
│
└── data/                           Runtime data (gitignored)
    ├── settings.json
    ├── chat_history.json
    ├── decisions.jsonl
    ├── emotion_history.jsonl
    └── usage_history.jsonl
```

---

## 11. License & Credits

- **Course**: Cyber-Physical Systems (CPS), TUM, Semester 2.
- **Group 15**: Pip — Aware Desktop Companion.
- Sub-teams: Backend, LLM, Vision, Motion.
- External open-source: LangGraph, LangChain, FastAPI, DeepFace, OpenAI Whisper,
  edge-tts, espeak-ng, mpg123, sox, Pillow, PlatformIO, Arduino, TB6612FNG
  reference design.

> For the formal requirement / acceptance criteria and application scenarios, see
> [docs/requirement_analysis.md](docs/requirement_analysis.md). For the engineering
> write-up (architectural choices, evaluation, future work) see
> [docs/technical_report.md](docs/technical_report.md).

> For the formal requirement / acceptance criteria and application scenarios, see
> [docs/requirement_analysis.md](docs/requirement_analysis.md).
