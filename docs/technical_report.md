# Pip — Aware Desktop Companion
## Technical Report

**Course:** Cyber-Physical Systems (CPS), TUM, Semester 2
**Group:** 15
**Project:** Pip — An LLM-driven cyber-physical desktop companion that monitors sedentary
screen use and user emotion and reacts through movement, voice, and expression.
**Document version:** 1.1 (2026-09-08)

---

## 1. Introduction

### 1.1 Background & application scenarios

Knowledge workers and university students spend six to ten hours per day in front of a
screen. The two side-effects of this habit are well documented: prolonged static sitting
is linked to back pain, eye strain, and cardiovascular risk; and emotional fatigue
accumulates silently because no tangible cue acknowledges it. Generic OS notifications
fail because they are impersonal, easy to mute, and disconnected from the user's
physical state.

Pip addresses both problems with a **physical companion** — a small wheel-based robot
sitting on the desk next to the monitor. It watches the user through a camera, tracks
how long the user has been on the screen, fuses these signals with on-board sensors,
and asks an LLM agent to decide *what to do next*: speak, change expression, roll a
little, or stop urgently. The companion works in several realistic scenarios:

- **Long study / work sessions** — timed stretch, water, eye-care nudges.
- **Emotion-aware support** — comforting the user when sadness or stress is detected.
- **Accessibility** — voice-first interaction for users who cannot easily check a screen.
- **Wellness research** — auditable, exportable sensor + decision logs for studying
  sedentary behaviour.

### 1.2 Core problem solved

Pip solves the **gap between software reminders and physical feedback**. Software
reminders can detect screen time but cannot see the user. Wearables can sense signals
but are easy to ignore. A physical, speaking, moving pet fills the gap: it sees, it
emotes, and it physically *interrupts* the user's flow at the moment a break is due.

### 1.3 Project goals & primary features

| Goal                       | Delivered feature                                                              |
|----------------------------|--------------------------------------------------------------------------------|
| Detect sedentary use       | `pc_client` foreground-app tracker + 30/60/90-minute decision ladder           |
| Detect emotion             | Dual-camera DeepFace stack (PC + Pi) with a deterministic failover arbiter (§4.5) |
| Make decisions             | Hand-built LangGraph `StateGraph` agents (sensor + chat + movement-planning) with strict decision priority |
| React physically           | Wheel motion via TB6612FNG within a configurable rectangular desk boundary, face on `/dev/fb0`, voice via profile-aware TTS or pre-rendered clip |
| Run multi-step behaviours  | `execute_sequence` tool + `pc/sequence.py` background executor (max 8 steps, edge-aware, voice-stop bypass) |
| Allow override             | Web console at `/app` with privacy gates, DND, persona, manual controls, live motion position, sequence status |
| Stay safe                  | Parameter clamping on three tiers, motion watchdog, simulated desk boundary, edge-distance clamp, emergency-stop bypass |
| Stay private               | Three server-side gates (move / camera / voice) + DND + local-only data        |
| Stay debuggable            | Decision ring buffer, JSONL logs, CSV export, simulated injection, `scripts/` toolchain |

### 1.4 Report structure

Section 2 reviews related work and our technology choices. Section 3 explains the
overall system design. Section 4 covers the most important implementation details and
the engineering trade-offs behind them. Section 5 reports what we tested and what we
observed. Section 6 discusses limitations and future work. Section 7 concludes.

---

## 2. Related Work & Technology Stack

### 2.1 Existing approaches and how Pip differs

Three categories of related solutions exist today:

1. **Software-only break apps** (e.g. TimeOut, Stretchly). They are easy to deploy but
   feel like pop-ups; users mute them within days and they cannot sense emotion at all.
2. **Wearables** (e.g. Apple Watch stand reminders). They sense motion but require
   charging and are often ignored because the cue is impersonal.
3. **Embodied social robots** (e.g. Qoobo, Vector). They have personality but their
   *decisions* are pre-scripted; they cannot adapt to a specific user's emotional
   rhythm in real time.

Pip is the first to combine all three ideas: a physical chassis, a software-level
sedentary + emotion sensor stack, and a **large-language-model decision core** that
chooses one tool call per state change. The LLM gives us adaptive persona, free-form
voice replies, and prioritisation across competing signals — none of which is
practical with rule-based scripts.

### 2.2 Core technologies chosen

| Layer               | Choice                            | Why                                                      |
|---------------------|-----------------------------------|----------------------------------------------------------|
| LLM agent           | LangGraph (`StateGraph`)          | Explicit control over the decision loop, easy to gate    |
| LLM provider        | MiniMax via OpenAI-compatible API | Low latency, English-quality, drop-in replacement         |
| Vision              | DeepFace (TF back-end)            | Native 7-class emotion output, no training required      |
| STT                 | OpenAI Whisper (local, base)      | Offline, ~140 MB, good English accuracy                  |
| TTS                 | `edge-tts` + `sox` FX, espeak-ng fallback, voice-library clips | High-quality cloud voice + reliable offline path + zero-latency cached clips |
| TTS profiles        | `baymax` / `rocky` in `voice/profiles.py` | One recipe bundles voice, per-tone rate/volume/pitch, sox chain, espeak fallback; live + cached + PC fallback all sound alike |
| Backend             | FastAPI + Uvicorn                 | Async-friendly, OpenAPI for free, easy to mock-test      |
| Motor node          | ESP32 + TB6612FNG                  | Real-time PWM, watchdog, simulated rectangular desk boundary, separate power rail |
| Motor control FW    | Arduino + PlatformIO              | Mature toolchain, debuggable over serial                |
| Pi I/O              | Pillow + `mmap(/dev/fb0)`         | Direct framebuffer write for the face                   |
| Motion bridge       | `pi/motion_serial.py` (serial HTTP bridge) | Single point that translates `motion_bridge.status()` → ESP32 ACK and exposes simulated position + edge distance over LAN |
| Auth                | `X-Pet-Secret` header             | Trivial to rotate, works on bare HTTP, no infra          |

### 2.3 Why these choices

- **LangGraph over `create_react_agent`** — the prebuilt wrapper hides the loop. We
  needed three things the wrapper does not give us cleanly: a *decision gate* before
  the LLM is called (so we do not pay tokens for redundant states), a *reflection
  step* on `FAILED:` tool returns, and an *executed-node path* for the console to
  draw. Hand-building the `StateGraph` made all three trivial.
- **DeepFace over a custom CNN** — DeepFace already returns the seven native classes
  (`happy / sad / angry / neutral / fear / disgust / surprise`) and gives a confidence
  score, which matches the LLM prompt's emotion vocabulary exactly. Building a custom
  model would have bought us little and cost us a training pipeline.
- **Local Whisper over cloud STT** — running STT locally keeps the mic audio on the
  user's machine, which is consistent with our camera-gate and voice-gate privacy
  guarantees. The `base` model is small enough to run on any developer laptop.
- **edge-tts + espeak-ng fallback** — cloud synthesis gives much better English
  prosody, but the desk robot must keep working when the network drops. The fallback
  to espeak-ng with tone-aware speed mapping is what kept our demos reliable.
- **ESP32 + TB6612FNG as a separate node** — putting the motor controller on a $5
  microcontroller with its own power rail isolates PWM noise and watchdog failures
  from the audio / LLM path. It also matches a real CPS fault-isolation pattern: a
  crash in one tier should not bring down the others.

---

## 3. System Design

### 3.1 Overall architecture

Pip is a three-tier cyber-physical system. Each tier has exactly one job and talks to
its neighbours through HTTP over the local Wi-Fi.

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

The end-to-end sensor → action cycle is:

```
sensor (Pi / camera / pc_client)
   → HTTP POST to PC :8001
   → pc/server._build_fusion_state() (deduplicate, gate, mix)
   → pc/server._handle_fusion()       (mode = dry_run | preview | normal)
   → pc/agent.run_agent()             (LangGraph state machine, one tool call)
   → pc/tools.<tool>()                (clamp, gate, HTTP POST to Pi)
   → pi/server.<endpoint>()           (clamp, forward motion to ESP32 / play TTS / write fb)
   → ESP32 or local hardware
```

### 3.2 Module decomposition

| Module                            | Responsibility                                                       |
|-----------------------------------|----------------------------------------------------------------------|
| `pc/server.py`                    | FastAPI :8001, fusion, decision gate, dispatch, sequence-aware       |
| `pc/agent.py`                     | Three LangGraph `StateGraph`s (sensor / chat / movement-planning) + system prompts |
| `pc/tools.py`                     | 15 `@tool`-decorated functions, server-side clamps and gates         |
| `pc/sequence.py`                  | Background multi-step executor for `execute_sequence` (§4.9)         |
| `pc/console.py`                   | `/app/*` web console router (incl. `/app/sequence/abort`, `/app/motion/status`, `/app/health/run`) |
| `pc/console_state.py`             | Settings persistence, gates, DND, ring buffer, metrics               |
| `pc/comm/pc_client.py`            | Foreground-app monitor → `/pc/upload`                                |
| `pc/vision/emotion_detector.py`   | Webcam loop, DeepFace, atomic snapshot writer                       |
| `pc/vision/vision_adapter.py`     | Polls the snapshot, posts to `/vision/upload`                         |
| `pc/camera_failover.py`           | Deterministic dual-camera failover arbiter (no LLM, §4.5)            |
| `pi/vision/face_detector.py`      | Pi-side lightweight DeepFace worker — the failover "search" camera   |
| `voice/stt.py` / `tts.py`         | Whisper STT, edge-tts + espeak-ng fallback, PC-side TTS             |
| `voice/profiles.py`               | TTS voice profiles (`baymax` / `rocky`) — voice, per-tone pacing, sox chain, espeak fallback |
| `voice/dialogue.py`               | `[[dialogue:continue|end]]` markers, language inference, wake names  |
| `voice/audio.py`                  | Low-pass / resample helpers (PC-side TTS conditioning)              |
| `pi/server.py`                    | FastAPI :8000, hardware executor, motion bridge to ESP32, voice library dispatch |
| `pi/voice_loop.py`                | Pi-side mic → PC `/transcribe` → `/voice` → `/speak`                 |
| `pi/expression_display.py`        | Pillow → RGB565 → `/dev/fb0` emoji rendering                         |
| `pi/motion_serial.py`             | Serial bridge to ESP32, simulated desk boundary, ACK parsing         |
| `pi/voices/manifest.json`         | Pre-rendered clip library for `play_voice` keys                      |
| `scripts/build_voice_library.py`  | Renders every play_voice key → WAV + manifest                       |
| `scripts/preview_voice.py`        | Synthesises side-by-side profile / voice previews                    |
| `scripts/check_stt.py`            | End-to-end STT sanity check (synthesise → transcribe → assert)       |
| `scripts/demo_failover.py`        | Walks the dual-camera arbiter through every transition               |
| `firmware/src/main.cpp`           | ESP32 Wi-Fi HTTP server + TB6612FNG + watchdog + simulated desk boundary + serial CLI |
| `comm/auth.py` / `vision_state.py`| Shared secret auth, vision snapshot schema v1                         |

The dependency direction is strictly downward: `comm/*` and `voice/*` are leaves;
`pc/server.py` and `pi/server.py` depend on them; `firmware/` is independent and only
needs the auth contract.

### 3.3 Decision flow & key design decisions

#### 3.3.1 Decision gate before the LLM

We do not call the LLM on every upload. `_handle_fusion()` first:

1. Builds a *signature* over the current state (emotion × continuous-time bucket ×
   edge × app).
2. Skips the call if the signature has not changed since the last successful call
   **or** if `LLM_MIN_INTERVAL_SECONDS` has not elapsed.
3. Dispatches by mode: `dry_run` prints the fused input, `preview` makes one real
   cloud call but executes nothing, `normal` runs the full agent.

This gate is what keeps Pip cheap to run. A user watching a 90-minute lecture can
generate hundreds of vision snapshots; only the *moments of change* (face appears,
emotion shifts, time bucket crosses 30/60/90 minutes) actually cost a token.

#### 3.3.2 Strict decision priority in the prompt

We encode the priority as a numbered list in the system prompt rather than relying on
the model to "do the right thing":

1. `edge_danger == true` → `emergency_stop()`
2. `continuous_time > T_URGENT` (90 min) → `play_voice("sit_90")`
3. `continuous_time > T_FIRM` (60 min) → `play_voice("sit_60")`
4. `emotion == "sad"` → `play_voice("comfort_sad")`
5. `emotion ∈ {"fear","angry"}` → `play_voice("comfort_stress")`
6. `continuous_time > T_GENTLE` (30 min) → `play_voice("sit_30")`
7. `emotion == "happy"` → `play_voice("happy_hi")`
8. otherwise → `noop()`

The list makes the agent's behaviour **deterministic on a fixed state**, which is
critical for a demo: the same `{"emotion":"sad","continuous_time":3700}` always
returns `comfort_sad`, regardless of LLM temperature. We tested that this is robust
across small prompt rewordings.

#### 3.3.3 Three-tier split and fault isolation

We considered a two-tier design (PC + Pi only) where the Pi would drive the motors
through GPIO. We rejected it for three reasons:

1. **Real-time safety** — PWM and motor braking benefit from a deterministic MCU; the
   Pi's Linux scheduler is good for audio but introduces jitter that made the bench
   test visibly uneven.
2. **Power isolation** — a stalled TT motor can pull >1 A; sharing that with the Pi
   risks brown-outs that crash the audio path. The TB6612FNG sits on its own 5 V rail.
3. **Failure containment** — if the ESP32 freezes, only motion stops. Voice, vision,
   and the LLM keep working. Conversely, an LLM hiccup cannot stall the motors.

The cost of the third tier is one more HTTP hop for motion commands, which is cheap
(typical sub-50 ms LAN latency in our tests).

#### 3.3.4 Privacy at the server boundary, not the UI

The three privacy gates (`move_enabled`, `camera_enabled`, `voice_enabled`) are
enforced inside `pc/tools.py` and `pc/server.py`. The UI checkbox is the *trigger*,
not the *enforcement*. Concretely:

- `move_enabled=false` makes every `move_*` / `turn_*` tool return
  `"FAILED: movement disabled by privacy switch"` before the HTTP request is built;
  the Pi is never contacted.
- `camera_enabled=false` substitutes the neutral fallback at the **fusion layer**, so
  no emotion data ever reaches the LLM or `emotion_history.jsonl`.
- `voice_enabled=false` blocks `/voice`, `/transcribe`, and `/app/say` with HTTP 403.

We measured: with the camera gate off, a 24-hour run produces zero rows in
`emotion_history.jsonl`. The gate is real, not cosmetic.

#### 3.3.5 Multi-step behaviours via `execute_sequence`

The LLM is not asked to *describe* a dance, patrol, or celebrate routine — it
returns a single `execute_sequence` tool call with a validated, ordered action
list. `pc/sequence.py` runs the routine on a dedicated background thread, so:

1. The LLM returns in one round; the choreography unfolds out-of-band.
2. The motion gate, the chat path, and the sensor path all see
   `is_sequence_active()` and behave accordingly:
   - sensor path skips new decisions (logged as `sequence active`),
   - `/voice` rejects ordinary chat with HTTP 423 *except* a clear
     stop / emergency-stop command, which bypasses both the LLM and the chat
     path, aborts the sequence, and posts `emergency_stop` to the Pi.
3. Every step's `on_error` policy (`abort` default, `continue` for forgiving
   routines) is respected, and edge-danger is re-checked before each step.
4. `pre_speak` / `post_speak` sentences go through Pi `/speak` so the same
   TTS pipeline plays them — no separate code path for the executor.

This separates the *plan* (LLM, one round, hot tools) from the *execution*
(deterministic, audited, abortable).

#### 3.3.5 Decision-record schema

Every decision (real or gated) is appended to a 50-entry ring buffer with this shape:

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

The `path` field is the executed node sequence in the `StateGraph`. It is what the
*Demo* tab uses to draw a mini state-machine visualisation on the page — a tiny but
important feature for explaining what the agent actually did.

### 3.4 Data and message flow

Three transmission patterns cover all traffic:

| Pattern   | Direction             | Examples                                          | Why this pattern                 |
|-----------|-----------------------|---------------------------------------------------|----------------------------------|
| **Push**  | Sensor → PC           | `pc_client`, `vision_adapter`, `pi_post`          | Sensors own the clock            |
| **Pull**  | Browser → PC          | Console `/app/*` 2-second polling                 | Browser-friendly, idempotent     |
| **RPC**   | PC → Pi → ESP32       | `/move`, `/speak`, `/set_expression`              | Synchronous, timeout-bounded     |

All bodies are JSON. All times are Unix epoch seconds. All numeric parameters are SI
(seconds, meters, normalised 0..1). The shared secret is the only auth today; in
production we would add TLS and per-device tokens.

### 3.5 Hardware Bill of Materials

The system is built from off-the-shelf components, grouped by which tier owns them.

| Tier  | Component                                | Role                                          |
|-------|------------------------------------------|-----------------------------------------------|
| PC    | Developer laptop or desktop              | LLM brain, DeepFace, Whisper STT, web console |
| Pi    | Raspberry Pi 5 (8 GB / 16GB)                    | Body host — gateway, audio, framebuffer, GPIO |
| Pi    | microSD card (32 GB, A2)                 | Raspberry Pi OS + Python venv                 |
| Pi    | USB-C 5 V / 3 A power supply             | Pi logic supply                               |
| Pi    | **MAX98357A** I²S amplifier module       | Class-D mono amplifier for the speaker        |
| Pi    | Small 4 Ω speaker                        | Voice output                                  |
| Pi    | USB webcam (e.g. Logitech C270)          | Vision source for DeepFace                    |
| Pi    | USB microphone (EMEET C950 or similar)   | Voice input (VAD-driven)                      |
| Pi    | Small SPI / DPI LCD panel                | Pip's face — rendered via `/dev/fb0`          |
| ESP32 | **ESP32-DevKitC** (ESP32-WROOM-32)       | Motor controller, Wi-Fi HTTP server           |
| ESP32 | **TB6612FNG** dual H-bridge module       | Two-channel motor driver                      |
| Motor | 2× TT 3-6 V gear motors (≈150 mA idle)   | Differential two-wheel drive                  |
| Motor | 2× rubber wheels + chassis hardware kit  | Wheels, mounts, hardware                      |
| Power | 5 V / ≥ 2 A regulated buck converter     | Separate motor supply rail (TB6612FNG `VM`)   |
| Power | 470 µF / ≥ 10 V electrolytic capacitor   | Bulk decoupling across motor `VM` / `GND`     |
| Misc  | Jumper wires, USB cables, breadboard / PCB | Wiring                                         |

A few notes on choices that mattered:

- **MAX98357A over a DAC + analog amp** — I²S keeps the audio path digital all the way
  to the speaker, which avoids a ground-loop hum that we *did* observe with an
  earlier USB sound card on the Pi 5. The `dtoverlay=max98357a,no-sdmode` overlay is
  the only firmware change required.
- **TB6612FNG over an L298N** — the L298N drops ~2 V across its bridge, which on a 5 V
  rail leaves only ~3 V at the motor. The TB6612FNG drops < 0.5 V, so the TT motors
  actually reach their rated torque.
- **Separate regulated 5 V rail for the motors** — a stalled TT motor can pull more
  than 1 A; sharing that current with the Pi risks brown-outs that crash the audio
  path. The 470 µF bulk capacitor absorbs the in-rush when the motors start.
- **ESP32 over Pi GPIO** — covered in §3.3.3; the firmware gives us a real watchdog
  and a serial CLI for bench testing, which the Pi's Linux scheduler cannot match.
- **Two USB webcams, one active at a time** — the PC webcam is the preferred vision
  source; a second USB webcam on the Pi runs a lightweight DeepFace worker as the
  failover "search" camera (§4.5). The `PiCameraSource` extension point in
  `pc/vision/camera_source.py` still reserves a future path for the Pi Camera
  Module (CSI), which would free the USB port.

---

## 4. Implementation

This section highlights the most important pieces of code, the engineering trade-offs
behind them, and the non-obvious problems we had to solve.

### 4.1 Environment and dependency setup

- **Python 3.11+** (3.14 also works in the venv we shipped).
- `requirements.txt` pins LangGraph, LangChain, FastAPI, OpenAI Whisper, edge-tts,
  pyttsx3, DeepFace, sounddevice, requests, python-dotenv, tenacity, pytest.
- The Pi has its own `pi/requirements.txt`. Since the dual-camera failover work it
  *does* include DeepFace for the lightweight search camera — pinned together with
  `tf-keras` and `opencv-python-headless` (which avoids the GUI/X11 dependencies a
  Raspberry Pi OS Lite image does not have) — but it still never pulls in Whisper;
  STT stays on the PC.
- macOS needs `brew install ffmpeg` for Whisper; Pi OS needs `portaudio19-dev`,
  `espeak-ng`, `mpg123`, `sox`, plus the `dtoverlay=max98357a,no-sdmode` line in
  `/boot/firmware/config.txt`.

### 4.2 The two LangGraph state machines

`pc/agent.py` defines **two** explicit `StateGraph`s that share the MCP tool layer
but follow different graphs. Both are hand-built — we deliberately did not use the
`create_react_agent` prebuilt wrapper.

#### 4.2.1 Sensor-decision agent (one tool call per state change)

```mermaid
stateDiagram-v2
    [*] --> BuildFusion
    BuildFusion --> DecisionGate : /fusion JSON
    DecisionGate --> GatedOut : [unchanged<br/>or cooldown] /log skip
    DecisionGate --> Prompt : [fresh sig<br/>cd ok] /build prompt
    GatedOut --> [*]
    Prompt --> LLM : /prompt + state
    LLM --> Tools : [has tools] /run tools
    LLM --> Done : [no tools] /record
    Tools --> LLM : [FAILED<br/>retry>0] /retry
    Tools --> Done : [retry out<br/>or OK] /record
    Done --> [*]
```

Why a state machine instead of a single prompt?

1. **Decision gating before the LLM** — a cheap pre-filter on signature change and
   `LLM_MIN_INTERVAL_SECONDS`. Suppressed entries are still logged for the *Decisions*
   tab without spending a token.
2. **Reflection** — when a tool returns `"FAILED: ..."`, the next loop iteration
   re-enters the `LLM` node with the failure in context, bounded by
   `LLM_MAX_RETRIES` (default 3).
3. **Timeout containment** — a `ThreadPoolExecutor` future wraps the whole run with
   `LLM_AGENT_TIMEOUT_SECONDS` (default 30 s), so a hung LLM cannot freeze the
   server.
4. **Auditability** — the executed node sequence is returned as `path: ["llm",
   "tools", "llm", "end"]` and rendered as a tiny state-machine visualisation on the
   *Demo* tab.

#### 4.2.2 Chat agent (with rolling memory)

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

Each final assistant message ends with **exactly one** machine-readable marker,
extracted by `voice/dialogue.py`:

- `[[dialogue:continue]]` — the reply asks a question, invites an answer, or the
  user's story is clearly incomplete. The voice loop keeps the mic warm.
- `[[dialogue:end]]` — the request is complete, the user said goodbye, or no
  immediate follow-up is expected. The voice loop stops listening.

This marker pair is what lets the same chat agent serve both the typed web chat
(marker is stripped before display) and the spoken voice chat (marker drives the
listen / stop state).

#### 4.2.3 Voice-command parsing

The sensor-decision agent's system prompt also handles voice input by mapping short
Chinese or English commands to a single tool call. This keeps a *single* LLM code
path for both sensor-driven and voice-driven decisions:

```
"向前走 / go forward"     -> move_forward(2, 0.8)
"后退 / go back"           -> move_backward(2, 0.8)
"左转 / turn left"         -> turn_left(1, 0.5)
"右转 / turn right"        -> turn_right(1, 0.5)
"转身 / 转一圈 / spin"      -> turn_around(direction="left", duration=2, speed=0.7)
"停 / stop"                -> stop_robot()
"紧急停止 / danger"        -> emergency_stop()
"打个招呼 / greet me"      -> play_voice("welcome")
"提醒我喝水"                -> play_voice("drink_water")
"鼓励我 / cheer me up"     -> play_voice("encourage")
"笑一个 / be happy"        -> set_expression("happy")
"说一段话..."              -> robot_speak("<short English sentence>")
not a command / chit-chat   -> noop()
```

A separate **movement-planning graph** (`MOVEMENT_SYSTEM_PROMPT_TEMPLATE` in
`pc/agent.py`, compiled into `movement_agent`) further refines ambiguous phrases
like *"go forwards please"* or *"could you spin around?"*. The planning call uses
`tool_choice="required"` and binds only the eight movement tools; the follow-up
reply call uses the same model with **no** tools bound, so a single tool call
always corresponds to a single physical movement. After both attempts, a
deterministic `_execute_clear_movement_fallback` regex pass provides a last-resort
safety layer for obviously clear commands (negated phrases still fail closed),
keeping basic motion reliable when the LLM misbehaves.

We tried the `create_react_agent` wrapper first. It was simpler, but it gave us
neither a place to *gate* the call before the LLM nor a way to capture the executed
node sequence for the console. Hand-rolling the graphs also made reflection on
`FAILED:` tool returns straightforward: we inject the failure as a `ToolMessage` and
loop the `LLM` node once more.

A 30-second `ThreadPoolExecutor` future wraps the whole run so a hung LLM call cannot
freeze the server. `LLM_MAX_RETRIES` (default 3) bounds the reflection loop.

### 4.3 MCP tools — full reference

Pip exposes **15 tools** in `pc/tools.py` as plain Python functions decorated with
`@tool`. Every tool returns a string: a success description, the spoken text, or a
`"FAILED: <reason>"` that the agent loop treats as a recoverable error.

| #  | Tool                                      | Implementation                                                            |
|----|-------------------------------------------|---------------------------------------------------------------------------|
| 1  | `play_voice(key)`                         | Look up the canonical reminder text in `_VOICE_TEXT` / `console_state`    |
| 2  | `robot_speak(text, tone)`                 | Custom TTS; returned text is handed to Pi `/speak`                        |
| 3  | `noop()`                                  | Pure no-op; used to end the turn without action                           |
| 4  | `set_expression(type)`                    | HTTP `POST /set_expression` to Pi; Pi renders emoji on `/dev/fb0`         |
| 5  | `move_forward / backward(duration, speed)`| HTTP `POST /move` to Pi → Pi forwards HTTP `POST /move` to ESP32          |
| 6  | `turn_left / right()`                     | Calibrated 90° turn at the fixed turn speed                              |
| 7  | `turn_around(direction)`                  | Calibrated 180° turn                                                       |
| 8  | `spin(direction)`                         | Calibrated 360° turn                                                       |
| 9  | `stop_robot()`                            | HTTP `POST /stop {"emergency": false}` → Pi → ESP32                      |
| 10 | `emergency_stop()`                        | HTTP `POST /stop {"emergency": true}` → Pi → ESP32; **always** bypasses move gate |
| 11 | `warn_user(level)`                        | HTTP `POST /warn` to Pi                                                  |
| 12 | `comfort_user(emotion)`                   | HTTP `POST /comfort` to Pi                                               |
| 13 | `execute_sequence(actions, ...)`          | Validate and run a bounded multi-step routine                            |

Combined tool rows represent paired functions (`move_forward` / `move_backward`
and `turn_left` / `turn_right`), bringing the registered total to 15.

Four cross-cutting concerns shaped the implementation:

- **Two-hop motion path.** Every `move_*` / `turn_*` / `stop_robot` /
  `emergency_stop` tool sends PC → Pi → ESP32. The PC clamps `duration ∈ [0.1, 30]`
  and `speed ∈ [0, 1]`, ships the JSON, and the Pi forwards the same JSON to the
  ESP32 (which re-clamps). Defence in depth: a runaway LLM cannot command unbounded
  motion even if the prompt were bypassed.
- **Server-side privacy gates.** `console_state.is_move_enabled()` short-circuits
  every motion tool at the PC *before* the HTTP request is built, so the Pi is
  never contacted. `voice_enabled=false` rejects `/voice`, `/transcribe`, and
  `/app/say` with HTTP 403. `camera_enabled=false` substitutes the neutral emotion
  fallback at the fusion layer. `stop_robot` and `emergency_stop` always pass
  through the move gate.
- **Fail-loud contract.** Every tool returns `"FAILED: <reason>"` on error, which
  becomes a `ToolMessage` in the next iteration. We tested that the agent picks a
  sensible fallback (typically `noop()`) when the Pi or ESP32 is offline. The Pi's
  error message itself — `Pi offline (cannot connect to <ip>)` — is surfaced back to
  the LLM verbatim, so the model can *explain* the failure rather than loop on it.
- **Path capture.** The executed node sequence is returned as `path: ["llm", "tools",
  "llm", "end"]`, which the console renders as a tiny state-machine visualisation on
  the *Demo* tab. This is what lets evaluators see, in real time, *what the agent
  actually did* on a given state — not just which tool was called.

### 4.4 Vision snapshot contract — why schema v1

We agreed with the Vision team on **schema v1** as the only shape the PC server will
accept:

```
   Webcam frame
        │
        ▼
 emotion_detector.py
   (DeepFace enforce_detection + face region check)
        │
        ▼  atomic file write (atomic_write_json)
 latest_emotion.json    <--- single live snapshot, schema v1
        │
        │  poll every 1 s
        ▼
 vision_adapter.py
   (validate via comm/vision_state.normalize_vision_snapshot)
        │
        │  HTTP POST /vision/upload  (X-Pet-Secret)
        ▼
 pc/server.py _build_fusion_state()
        │
        ▼  (camera gate => neutral fallback if disabled)
 LangGraph agent input
```

The live JSON snapshot is the device-independent contract:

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

The schema is strict for a reason: the LLM sees whatever shape the fusion layer
emits, and silently changing that shape would silently change behaviour.

Four detector statuses gate the LLM cleanly:

| Status           | Meaning                                  | LLM sees                          |
|------------------|------------------------------------------|-----------------------------------|
| `ok`             | Face + emotion detected                  | Real emotion                      |
| `no_face`        | Frame analysed, no face present          | Neutral fallback                  |
| `camera_error`   | Camera unreachable / failed to open      | Neutral fallback                  |
| `detector_error` | DeepFace internal failure                | Neutral fallback                  |

The fallback is `{"emotion": "neutral", "confidence": 0.0, "face_detected": false}`,
which is also exactly what the **camera gate** substitutes when the user has turned
the camera off. The LLM therefore cannot distinguish "no one in the room" from
"camera disabled" — both are treated as "no fresh evidence".

**Smoothing.** `emotion_detector.py` averages the seven-class emotion scores over a
rolling **five-second window** (`VISION_OBSERVATION_WINDOW_SECONDS`) to avoid
reacting to a single unstable frame. A `no_face` or `camera_error` / `detector_error`
result is published *immediately*, so the LLM sees state changes — like the user
walking away from the desk — without smoothing lag.

`comm/vision_state.py` exposes a `VisionSnapshotWriter` that does atomic writes
(write-to-temp + `os.replace`) so the `vision_adapter` never reads a half-written
JSON file. We caught one race-condition bug this way during integration: a forked
worker was occasionally reading the JSON mid-write before we added the atomic
rename.

Both camera workers — the PC webcam and the Pi search camera — publish exactly
this contract; how the system decides *which* source is trusted at any moment is
the subject of §4.5.

### 4.5 Vision subsystem — dual-camera failover (Vision team)

The vision stack grew from "one webcam on the PC" into a **two-camera system in
which exactly one camera is active at any time**. The PC webcam is the preferred
source; the USB camera on the Pi is a temporary "search" fallback that looks for
the user when the PC camera has seen nobody for a while. The switch is decided by
a small deterministic state machine — deliberately **without** the LLM, so camera
switching costs no tokens, has zero LLM latency, and keeps working when the LLM
API is down.

#### 4.5.1 Two camera workers, one shared detection core

Both workers run the *same* detection pipeline — `analyze_frame()` (DeepFace),
the `EmotionSmoother` rolling average, and the atomic `VisionSnapshotWriter` are
imported from `pc/vision/emotion_detector.py` — so the two sources cannot drift
apart in behaviour. They differ only in tuning:

| Aspect              | PC worker (`pc/vision/emotion_detector.py`) | Pi worker (`pi/vision/face_detector.py`)        |
|---------------------|---------------------------------------------|-------------------------------------------------|
| Role                | Primary / home state                        | Search fallback ("peek")                        |
| Camera              | PC webcam                                   | USB webcam on the Pi (640×480)                  |
| Detector backend    | `retinaface` (accuracy-first)               | `opencv` (`yunet` also supported) — lighter     |
| Analysis interval   | 0.75 s (`VISION_ANALYSIS_INTERVAL_SECONDS`) | 2 s (`PI_VISION_ANALYSIS_INTERVAL_SECONDS`)     |
| Arbiter poll policy | **fail-open**: keeps running if PC server is unreachable | **fail-closed**: goes standby on any error |
| Output              | `latest_emotion.json` (schema v1) → `vision_adapter` → `POST /vision/upload` | identical contract, `source="pi_camera"`, uploaded every 2 s |

The Pi worker additionally aggregates its session history into
`detections.json` and derives the live `latest_emotion.json` snapshot locally;
only the compact snapshot crosses the network, never images.

Two Pi-specific choices keep the search camera cheap:

- **Standby with the camera closed.** While the arbiter says `pc_camera` is
  active, the Pi worker releases the `cv2.VideoCapture` device entirely and
  idles on a 2-second poll of `GET /vision/active` — near-zero CPU, and the USB
  camera is literally off.
- **CPU priority below audio.** `pi/start.py` launches the detector under
  `nice -n 10`, so DeepFace inference can never starve the voice path: TTS
  playback and microphone capture always win the scheduler.

#### 4.5.2 The failover state machine

`pc/camera_failover.py` implements the arbiter as a hysteresis state machine
with two timers (all values in seconds, hot-reloadable from the console
*Settings* tab):

```mermaid
stateDiagram-v2
    [*] --> PC_CAMERA
    PC_CAMERA --> PC_CAMERA : face seen / t := 0
    PC_CAMERA --> PI_CAMERA : t ≥ 5 s without a face (pc_no_face) / t := 0
    PI_CAMERA --> PI_CAMERA : face seen && t < 30s — stay, dwell keeps running
    PI_CAMERA --> PC_CAMERA : no face for 5 s (pi_gave_up) / t := 0
    PI_CAMERA --> PC_CAMERA : dwell ≥ 30 s (pi_dwell_expired) / t := 0
```

| Timer      | Meaning                                             | Reset by                          |
|------------|-----------------------------------------------------|-----------------------------------|
| `t`        | FSM-internal: PC — seconds since the PC camera last saw a face; Pi — dwell time in the Pi state | Any switch (`t := 0`); a face seen on PC also resets it |
| `t_absent` | Seconds since *either* camera saw a face            | **Only** a real face detection — never a switch |

The 30‑second maximum dwell is unconditional: even if the Raspberry Pi continues to detect a face, control reverts to the preferred PC camera due to its superior expression recognition quality. The PC camera offers a more favourable viewing angle on the user and sufficient compute capacity to run the accuracy‑first RetinaFace backend. As a result, the Pi serves only as a short‑lived search fallback, never as the primary source. Consequently, every re‑entry into the PC camera state restarts the full 5‑second probe window, which effectively prevents rapid flapping and ensures stable camera selection.

The two timers exist for different consumers. `t` drives switching; `t_absent`
drives **proactive engagement**: it is exported into the fusion state as
`user_absent_s`, and when it crosses the console-configured activity level
(`engagement`: off / low = 30 min / medium = 15 min / high = 5 min) the LLM is
nudged to speak up on its own. A naive design would reuse `t`, but `t` never
grows past the dwell time because every switch resets it.

Because the arbiter must keep working when a camera dies silently, transitions
are evaluated on **two** triggers: `observe()` on every `/vision/upload` from
the active source, and `tick()` inside every `GET /vision/active` poll. If the
active Pi stops uploading (crash, network loss), its silence counts as "no
face" after `VISION_STALE_AFTER_SECONDS` and the give-up edge fires on the next
tick — the system degrades back to the PC camera instead of sticking forever.

#### 4.5.3 Arbitration and mutual exclusion

Three mechanisms together guarantee "one camera at a time, no cross-talk":

1. **A single switch.** The arbiter's `active_source` is the only authority.
   Both workers poll `GET /vision/active` (auth-free, read-only) and sleep
   while their source is not active.
2. **Asymmetric failure policies.** The PC worker is *fail-open* (if the poll
   fails it keeps running — it is the preferred source anyway), while the Pi
   worker is *fail-closed* (any error → standby). Two cameras can therefore
   never run at once due to a network partition: at worst, only the PC camera
   keeps going, which is the safe default.
3. **Per-source slots in fusion.** `_build_fusion_state()` stores the latest
   snapshot of each source in its own slot, so a standby worker's late or
   stale upload can never overwrite the active source's data. Fusion reads
   *only* the active slot; standby uploads are logged as
   `(standby, not fused)` and dropped. When the camera privacy gate is off,
   both slots are bypassed and the LLM sees the neutral fallback as before,
   with `active_camera: "disabled"` and `user_absent_s: 0`.

All thresholds (`enabled`, `pc_no_face_seconds`, `pi_max_dwell_seconds`,
`pi_give_up_seconds`) live in the console settings under `camera_failover`,
are validated against server-side bounds (1–60 s / 5–600 s / 1–120 s), and take
effect without a restart. `tests/test_camera_failover.py` covers the full
transition table, including the dead-Pi tick path and the dwell cap.

#### 4.5.4 DeepFace on the Pi — making it fit

DeepFace pulls in TensorFlow, which is heavy for a Pi. Three decisions made it
practical:

- **`opencv-python-headless` + `tf-keras`** in `pi/requirements.txt` — no GUI
  stack on a headless Lite image, and the Keras 3 compatibility shim DeepFace
  needs.
- **A lighter detector backend** (`opencv` or `yunet` instead of `retinaface`)
  and a relaxed 2-second frame interval roughly quarter the inference load
  compared with the PC worker, while the shared `EmotionSmoother` keeps the
  published emotion stream just as stable.
- **Detection is best-effort, audio is not.** Under CPU contention the
  `nice`-degraded detector simply publishes later; the voice loop (VAD →
  Whisper on the PC → TTS) keeps its real-time feel because the scheduler
  always prefers it.

#### 4.5.5 Expression display — the robot's face

Vision input has a visual counterpart: Pip's own face.
`pi/expression_display.py` renders one large emoji per expression and writes it
straight to the Pi's framebuffer — Pillow builds an RGB image, converts it to
little-endian RGB565, and `mmap` blits it into `/dev/fb0`. No X server, no
desktop environment. Six expressions cover the public `set_expression`
contract: `happy 😊 / sad 😢 / angry 😠 / neutral 😐 / tired 😴 / warning 😨`.
The glyph is auto-fitted to the panel (fill ratio 1.00, measured on the font's
ink box rather than the em box) with a font fallback chain
(WenQuanYi Zen Hei → DejaVu) so the render works on any stock Pi OS image.

The call chain is a good example of the typed-enum contract between teams: the
LLM can only request one of the six names, `pc/tools.py` validates it, the Pi
server re-validates it, and the renderer's emoji map is total over the enum —
an unknown expression is impossible by construction, not by convention.

### 4.6 ESP32 firmware — the safety details

`firmware/src/main.cpp` is production-grade (not a stub):

- **Wi-Fi station mode**, retries every 10 s if disconnected; HTTP server only starts
  on a live connection.
- **TB6612FNG driver** with separate regulated 5 V on `VM` and a 470 µF bulk cap.
  `STBY` is held LOW on idle and only pulled HIGH while a move is in flight.
- **Parameter clamping** mirrored on the firmware: `duration ∈ [0.1, 30]`,
  `speed ∈ [0, 1]`.
- **Simulated rectangular desk boundary** — `boundaryLengthMs` (boot-forward axis)
  and `boundaryWidthMs` (boot-right axis), configurable through `POST /motion/config`
  on the Pi (range 1–3600 s of motor run-time). The firmware tracks a signed
  world position `(forward, right)` in milliseconds of accumulated travel,
  rejects a move that would push the position past either limit, and reports the
  predicted `remaining_after_move_seconds` in its ACK so the PC can show the
  edge distance in the dashboard.
- **Watchdog** — the firmware records `motionDeadlineMs = millis() + duration*1000`
  on every move and stops in `loop()` when the deadline expires, even if the HTTP
  client disappears.
- **Auth** — every `POST` requires `X-Pet-Secret`; an empty `PET_SECRET` is rejected
  to prevent accidentally deploying an unauthenticated motor controller.
- **Serial CLI fallback** — bench-test commands (`f 0.35 1.0`, `b`, `l`, `r`, `s`,
  `e`, plus `boundary L W` to set the simulated boundary) work without Wi-Fi,
  which made hardware bring-up much faster.
- **Motor inversion flags** — left and right motors mounted on opposite sides need
  opposite polarity for forward motion; the firmware exposes
  `LEFT_MOTOR_INVERTED` / `RIGHT_MOTOR_INVERTED` and per-wheel `*_SPEED_SCALE`
  constants for trim.

### 4.7 Multi-step sequence executor — `pc/sequence.py`

The LLM can plan a routine in **one** round; the routine itself runs
deterministically on a background thread so the LLM is never blocked by
physical motion. `execute_sequence` is the only tool exposed to the chat agent
that is intentionally **not** in `_tools_by_name` — nested execution would let
the model run a sequence inside a sequence, so the executor calls the rest of
the tool registry directly.

```mermaid
stateDiagram-v2
    [*] --> Validate
    Validate --> Reject : invalid / oversize / running
    Validate --> PreSpeak : accept / spawn worker
    PreSpeak --> Step
    Step --> Step : ok + on_error=continue
    Step --> Abort : FAILED + on_error=abort
    Step --> Abort : edge_danger
    Step --> Abort : sequence_timeout
    Step --> WaitMotion : ok + motion tool
    Step --> SpeakInline : ok + voice tool
    WaitMotion --> Step : deadline reached / no abort
    SpeakInline --> Step
    Step --> PostSpeak : all steps done
    PostSpeak --> [*]
    Abort --> [*]
```

Three properties matter:

- **Bounded plan.** `_validated_plan()` rejects empty / non-list actions,
  every step's tool must be in `SEQUENCE_ALLOWED_TOOLS` (no nesting, no
  `emergency_stop` / `noop` / `warn_user` / `comfort_user`), and the plan is
  capped at `SEQUENCE_MAX_STEPS` (default 8). Anything else returns
  `FAILED: <reason>` to the LLM, which then re-plans.
- **Bounded time.** The worker records `deadline = monotonic() + SEQUENCE_TIMEOUT_SECONDS`
  (default 90). Both the pre-step check and the post-motion wait loop re-check
  that deadline and the abort event; either causes a graceful `stop_robot`
  and an `aborted: sequence_timeout` record.
- **Motion owned until completion.** While `is_sequence_active()` is true:
  - `_handle_fusion()` returns early with `"sequence active, sensor decision skipped"`,
    so a state change cannot pre-empt the choreography,
  - `/voice` rejects ordinary chat with HTTP 423 (`busy executing sequence`),
    but a clear stop / emergency-stop command bypasses the chat agent
    entirely, calls `abort_sequence("voice_stop")`, and posts
    `emergency_stop` to the Pi directly,
  - `pc.console` exposes the live sequence via `/app/state` and lets the
    evaluator force-stop it with `POST /app/sequence/abort`.

Motion waiting is anchored to the **ESP32 ACK** rather than to the LLM's
declared duration: the worker parses the `duration=…s` token that each
movement tool returns (or falls back to the calibrated `_TURN_90_SECONDS`),
then `Event.wait(timeout=_POLL_SECONDS)` for that long, re-checking edge and
the deadline every poll. The net effect is "one physical movement per step,
with the *actual* duration the firmware accepted, regardless of what the LLM
asked for".

The whole execution is appended to the decision ring buffer as one
`execute_sequence` action with a `steps` array, so the *Decisions* tab can
show, for a single chat reply, the full audit trail of every tool that ran,
its latency, and whether the worker waited, spoke inline, or aborted.

### 4.8 Web console — observability over CLI

The console (`pc/static/console.html`) is a single self-contained HTML page served
from `pc/server.py`. No CDN, no build step. Eight tabs cover the full system:

| Tab        | Purpose                                                                  |
|------------|--------------------------------------------------------------------------|
| Overview   | Status cards, last decision, gate/DND indicators (A1); live sequence status (`/app/state`), live motion position (mm) and edge distances from `/app/motion/status` |
| Decisions  | Timeline of the last 50 decisions, greyed-out = gated (A2); sequences appear as one record with their full step list |
| Chat       | Web text chat that shares memory with voice chat (B6 / A3)               |
| Control    | Emergency stop (B2), directional remote + speed slider (B3), expression buttons (B4), say-for-it (B5), abort-sequence button while `sequence.active` |
| Settings   | Three privacy gates (B1), sit thresholds + cooldown (C1), DND (C2), persona + pet name (C3), TTS voice/rate (B8), camera failover thresholds + engagement level (§4.5), rectangular desk boundary (length × width) |
| Data       | Screen usage chart (D1), emotion curve (A5), reminder response-rate (D2), LLM metrics (F1), LLM report (D3), CSV export (D4) |
| Demo       | Simulated state injection (E1), state-machine visualisation (E2), one-click demo script (E3) |
| System     | Health probe (A6), log viewer (A7), on-demand health check (`POST /app/health/run`) |

The non-obvious decisions were:

- **`GET` is auth-free, `POST` requires `X-Pet-Secret`.** This lets evaluators open
  the dashboard freely during a demo, while every state-changing endpoint stays
  gated. The first time the page does a write, it pops up a *Pair Device* dialog;
  the user enters the secret (default `desktop-pet-dev-secret-2026`), and the
  browser caches it in `localStorage` for all subsequent requests automatically.
  No login screen, no JWT round-trip.
- **Three-server gate.** The console surfaces the gate state in the *Settings* tab,
  but the *real* enforcement lives in `pc/tools.py` and `pc/server.py`:

| Gate              | Where enforced                                                            | Effect when off                                       |
|-------------------|---------------------------------------------------------------------------|-------------------------------------------------------|
| `move_enabled`    | `pc/tools.py` (`move_*` short-circuited), `/app/control` move blocked     | Robot cannot move; `stop` / `emergency_stop` always pass |
| `voice_enabled`   | `/voice`, `/transcribe`, `/app/say` → HTTP 403                            | Mic / TTS paths disabled                              |
| `camera_enabled`  | `_build_fusion_state()` substitutes neutral emotion before LLM            | Camera data never reaches the LLM and is never written to disk |

  We tested that toggling the camera gate off in the UI immediately drops the
  `emotion_history.jsonl` write rate to zero — the gate is real, not cosmetic.

- **Do-Not-Disturb.** Manual `dnd_snooze_min`, scheduled daily window, or absolute
  `until_ts`. Sensor-driven LLM decisions are skipped (still logged as
  `gated_by="dnd"` in the decision record). The emergency-stop path still passes.
  Manual chat, manual remote control, and "say"-for-it still work — the user can
  always *choose* to talk to the robot, even during quiet hours.

### 4.9 Key engineering problems we solved

| Problem                                                | Solution                                                                  |
|--------------------------------------------------------|---------------------------------------------------------------------------|
| Repeated LLM calls on identical states                  | Decision gate on signature + `LLM_MIN_INTERVAL_SECONDS`                   |
| LLM hangs indefinitely                                 | `ThreadPoolExecutor` future with 30-second timeout                        |
| Tool failures silently breaking the agent             | `"FAILED: <reason>"` contract + reflection + retry budget                |
| Race in vision snapshot file                           | Atomic temp-write + `os.replace` in `VisionSnapshotWriter`                |
| Echo loop — robot hears itself                         | Pause mic during TTS playback in `pi/voice_loop.py`                       |
| Edge-detection for emergency stop                      | LLM hard-coded priority rule 1, bypasses DND and motion gate              |
| 5 V motor brown-out crashing the Pi                    | Separate regulated 5 V rail for `VM`, 470 µF bulk cap                     |
| Whisper missing ffmpeg on macOS                        | Documented `brew install ffmpeg`, server restart to inherit PATH          |
| TTS failing offline                                   | `edge-tts` primary → voice-library clip → espeak-ng fallback with tone-aware speed map |
| Robot rolling off the desk                             | Simulated rectangular desk boundary enforced on ESP32; `/motion/status` exposes edge distance |
| User saying "stop" mid-dance                           | Sequence executor accepts voice stop / emergency commands during a choreography |
| Live and cached clips sounding different               | Voice profile is shared between live synthesis (`edge_tts.Communicate` + sox) and `scripts/build_voice_library.py` |
| English-only voice override turning Chinese to gibberish | `voice_supports()` rejects overrides that cannot pronounce the requested language |

### 4.10 Voice pipeline — profiles, library, language

The pet's character voice is treated as a **recipe** in
`voice/profiles.py`, not as a free-form configuration. A profile bundles:

- the edge-tts neural voice per spoken language (`edge_voice`, `edge_voice_zh`)
  plus an English↔Chinese pair so the character timbre does not flip when the
  user switches language,
- per-tone rate / volume / pitch (`normal`, `friendly`, `warning`),
- the sox effect chain applied on the Pi (`sox_effects`),
- the espeak-ng offline voice, words-per-minute and pitch (per language,
  `en-us` / `cmn`).

Two profiles ship today:

- **`baymax`** *(default)* — Andrew neural voice, slow pacing
  (−32/−30/−24 %), light reverb and bass, low-pass roll-off. Chinese replies
  speak through `en-US-AndrewMultilingualNeural` so the character keeps the
  same timbre across languages.
- **`rocky`** — Guy neural voice, pitch-up + chorus + reverb chain, espeak-ng
  fallback at 130–175 wpm.

Selecting `TTS_PROFILE=rocky` switches every TTS path on the Pi, the
PC-side fallback announcement, and the pre-rendered clip library to that
recipe.

The **voice library** (`pi/voices/manifest.json`, built with
`scripts/build_voice_library.py`) is a per-profile set of pre-rendered WAVs for
the `play_voice` keys. Each entry records the rendered text and tone. On
`/speak`, when the request carries a `voice_key` and no console voice/rate
override, the Pi loads `manifest.json`, asserts that the entry's text matches
the request's text exactly, that the tone matches, and that the manifest was
recorded with the currently active profile. If every check passes the clip is
played with `aplay`; otherwise the request falls through to live synthesis
without surfacing a warning. Mismatches are silent by design — a stale clip
must never win over a freshly synthesised sentence.

Language handling is centralised in `voice/dialogue.py`:

- `text_language(text)` infers the language from the characters present,
  falling back to `en` when no CJK ideographs appear,
- `normalize_language(code)` accepts loose tags (`zh-CN`, `english`, …) and
  returns `en` / `zh` or the empty string,
- `wake_name(language)` returns the wake word for the requested language.

The Pi's `/speak` endpoint accepts an optional `language` hint; when the
hint is missing or unknown it re-derives the language from the text, so an
older Pi client still gets a voice that can pronounce the reply. The PC's
`/voice` response carries `language` so the Pi can pick the right voice
without re-deriving.

Per-request console overrides (B8) are layered on top with this precedence:
**explicit request `voice` > `TTS_VOICE` env > profile voice for the
language**. `voice_supports()` rejects an override that cannot pronounce the
requested language so an English-only console setting never turns a Chinese
reply into gibberish.

### 4.11 Developer scripts (`scripts/`)

Four operator scripts round out the repository:

- **`build_voice_library.py`** — collects every `play_voice` key, renders it
  through `edge-tts` with the active profile's chain, and writes
  `manifest.json` + per-key WAVs. Run on the Pi so the cached clips use the
  same sox chain that live synthesis uses.
- **`preview_voice.py`** — generates side-by-side MP3 previews of every
  profile / neural voice combination without committing to a profile, so the
  character voice can be auditioned on the developer laptop.
- **`check_stt.py`** — synthesises known sentences, transcribes them with
  Whisper, and asserts a target accuracy. Used to detect model regressions
  after a Whisper upgrade.
- **`demo_failover.py`** — drives the dual-camera arbiter through every
  transition (PC→Pi on no-face, Pi→PC on dwell expiry, Pi→PC on dead Pi)
  with synthetic snapshots, so the arbiter's behaviour can be re-verified
  after a config change without a live camera.

---

## 5. Experiments & Results

### 5.1 Test environment

- **PC**: Windows 11 + Python 3.11 in venv. MiniMax M2.5-highspeed as the LLM.
- **Pi**: Raspberry Pi 5 with MAX98357A + speaker + framebuffer display + USB webcam.
- **ESP32**: ESP32-DevKitC + TB6612FNG + 2× TT motors on a separate 5 V rail.
- **Network**: All three on the same Wi-Fi LAN, X-Pet-Secret rotated to the same value.

### 5.2 Test plan

We ran six classes of tests:

1. **Unit tests** (`pytest tests/ -v`) — gating, agent preview, console, Pi server,
   and the camera-failover arbiter (`tests/test_camera_failover.py` covers the full
   transition table, including the dead-Pi tick path). 27 test files, all passing
   at submission. New coverage for this revision: `test_sequence.py`
   (validate / step / abort / edge-danger / timeout for `execute_sequence`),
   `test_pi_voice_library.py` (manifest gate on the Pi), `test_voice_profiles.py`
   (language-aware voice overrides), `test_voice_library_pc.py` (PC-side clip
   selection), `test_motion_serial.py` (ESP32 ACK parsing and motion bridge
   status), and `test_expression_display.py`.
2. **Sensor-driven decision tests** — `tests/test_gating.py` verifies that each
   priority in §3.3.2 produces the expected tool call on a fixed fixture, including
   gating behaviour on duplicate signatures and cooldown.
3. **End-to-end voice loop** — `test_pi_voice.py` plus manual STT → agent → TTS
   round-trips on the Pi. `test_speak_language.py` exercises the language
   inference across English, Chinese, and mixed utterances.
4. **Motor bench tests** — serial CLI on the ESP32 at low PWM with the wheels off
   the desk (commands `f`, `b`, `l`, `r`, `s`, `e`, plus `boundary L W` to set the
   simulated boundary), then live HTTP commands over LAN with the chassis on the
   desk. The `/motion/status` endpoint is polled during the run to confirm the
   firmware tracks the simulated position correctly.
5. **Privacy gate verification** — toggling each gate and observing JSONL write
   rate, HTTP status codes, and tool return values.
6. **Sequence demo** — manual: request a dance from the chat agent, observe the
   executor log every step in the *Decisions* tab, then issue a voice stop
   mid-dance and confirm the robot halts within one tool round.

### 5.3 Headline results

| Metric                                            | Target                          | Achieved                                |
|---------------------------------------------------|---------------------------------|-----------------------------------------|
| LLM call latency (preview mode)                   | ≤ 3 s median                    | ~1.6 s median, ~3.5 s P95               |
| `/move` round-trip PC → Pi → ESP32                | ≤ 200 ms                        | ~80 ms typical, ~140 ms P95             |
| `/speak` round-trip (voice-library clip)          | ≤ 500 ms for a 1-sentence reply | ~250 ms typical                          |
| `/speak` round-trip (edge-tts primary)           | ≤ 6 s for a 1-sentence reply    | ~3.5 s typical                          |
| `/speak` round-trip (espeak-ng fallback)         | ≤ 2 s for a 1-sentence reply    | ~1.1 s typical                          |
| Motion boundary round-trip PC → ESP32             | ≤ 250 ms                        | ~110 ms typical                         |
| Tool failure recovery (Pi offline)                | agent picks `noop()` or sensible fallback | observed in 5/5 manual tests |
| Voice-stop bypass during sequence                 | halts motion within one LLM round | confirmed in `tests/test_sequence.py` + manual drill |
| Camera gate off → `emotion_history.jsonl` writes  | 0 writes                       | 0 writes                                |
| `LLM_DRY_RUN=true` reproducibility                | byte-identical across runs       | achieved                                |
| Decision priority ordering on the priority list   | 8/8 in order                    | 8/8                                     |
| Emergency stop on `edge_danger=true`              | bypasses DND and move gate     | confirmed in tests + manual drill       |
| Unit tests passing                                | 100%                            | 100%                                    |

### 5.4 Demo observations

The most informative live demo was a **30-minute writing session**:

- The 30 / 60 / 90-minute thresholds each fired exactly once, in order, with the
  correct voice preset and the correct expression change on the framebuffer.
- DeepFace produced a rolling average that smoothed out a single one-second
  distraction, so the LLM did not over-react.
- The decision gate dropped roughly 85% of the vision snapshots (most frames were
  within the same signature) — only state changes consumed tokens.

A second illustrative demo was a **dance request mid-session**:

- The chat agent returned a single `execute_sequence` call (4 steps, 1 optional
  pre-speak) instead of a back-and-forth turn per move.
- The *Decisions* tab drew the resulting tool list under one record, with the
  per-step latency and `wait_seconds` matching the ESP32 ACK's reported
  duration.
- Half-way through the routine, a spoken "停" halted the chassis within one
  HTTP round-trip; the executor recorded `aborted: voice_stop` and the chat
  side returned the language-appropriate reply.

The most important qualitative result: when the agent detected a sad face and spoke
`comfort_sad`, the user's reaction was that the reminder *felt* different from a
notification. The persona, the voice, and the small physical gesture together gave it
a presence that a pop-up cannot match.

---

## 6. Discussion & Limitations

### 6.1 Where the system falls short today

- **No camera-mount movement.** Both cameras are static; the dual-camera failover
  (§4.5) widens the effective *field of view* but the robot still cannot "look at"
  the user. The `PiCameraSource` extension point in `pc/vision/camera_source.py`
  (CSI Pi Camera Module streaming) is not implemented, and there is no pan/tilt
  mount.
- **Simulated boundary, not a real one.** The rectangular desk boundary enforced
  by the ESP32 is tracked in milliseconds of motor run-time, not from a real
  position sensor; a slip or stalled wheel would let the chassis leave the
  virtual edge. Wiring IR / ultrasonic sensors into `pi/comm/pi_post.py` would
  close that loop, but until then the boundary is a soft contract enforced
  whenever the motors actually turn.
- **Decision latency under burst load.** When the user changes activity rapidly,
  several distinct signatures can fire within seconds. We rely on
  `LLM_MIN_INTERVAL_SECONDS` to throttle, but a smarter scheduler that weighs the
  priority of the new signal against the time-since-last-call would feel more
  responsive.
- **No per-app usage policy.** All foreground apps count equally; "the user has been
  in VS Code for 90 minutes" is treated the same as "the user has been in YouTube
  for 90 minutes". A configurable allow / deny list would help.
- **Production hardening.** `X-Pet-Secret` over plain HTTP is fine for a CPS course
  demo on a trusted LAN but would not pass an enterprise security review. TLS, per-
  device tokens, and rate limiting would be the next steps.
- **LLM cost and latency.** Even with the gate, a long day of demos can issue
  hundreds of calls. A local small model (e.g. a 7B quantised through `llama.cpp`) is
  the natural next step for cost and offline operation.
- **Sequence plan is opaque to the user.** The chat agent returns a
  `execute_sequence` tool call but the *Decisions* tab only shows it after the
  executor finishes. A streaming progress view (which step is running, ETA from
  `wait_seconds`) would make long routines less mysterious during demos.

### 6.2 Engineering trade-offs we made

- **LangGraph over `create_react_agent`.** We paid more code for explicit control
  over the loop. Worth it for the decision gate, the reflection path, and the
  executed-node path that the console visualises.
- **Three graphs (sensor / chat / movement-planning) instead of one.** The
  movement-planning graph binds only motion tools with `tool_choice="required"`
  on the planning call and **no** tools on the reply call, so a single chat
  turn can never trigger two physical moves. Worth the extra compile cost for
  the safety guarantee.
- **Sequence executor in its own module.** We considered letting the chat agent
  walk through the sequence itself, but a long dance would burn tokens on every
  step. The bounded executor gives us deterministic timing, edge re-checking,
  and audit records without spending a single LLM round between steps.
- **Hand-written decision priority in the prompt.** We could have built a small
  rule engine outside the LLM, but the prompt approach lets the agent still handle
  voice commands (which are not on the priority list) without a second pipeline.
- **`edge_danger` over a separate "always-stop" channel.** We considered a hardware
  kill-switch on the ESP32 driven directly by an IR sensor, bypassing the LLM. We
  chose not to: it would have removed the LLM's ability to *explain* an emergency
  stop, and our watchdog already protects against an LLM hang.
- **ESP32 over Pi-GPIO.** We accepted an extra HTTP hop for motion in exchange for
  real-time PWM safety and power isolation. On a quiet LAN the hop is invisible.
- **Whisper local over cloud STT.** We accepted ~140 MB and ~1 s latency for the
  guarantee that the mic audio never leaves the laptop. Same reasoning as the
  camera gate.
- **Voice profiles as data, not code.** We could have hard-coded two voice
  presets; instead `voice/profiles.py` keeps the live synthesis chain, the
  pre-rendered clip library, and the offline fallback in lock-step. Adding a new
  character is one dataclass.
- **Coarse three-tier split.** We rejected a single-Linux-box design because it
  would have hidden the fault isolation story that is central to a CPS course.

### 6.3 Future work

- Wire a real IR / ultrasonic edge sensor to `pi/comm/pi_post.py` and feed the
  measured distance into the ESP32 boundary so the simulated position is
  replaced with a sensed one.
- Implement `PiCameraSource` (CSI Pi Camera Module) and consider a pan/tilt mount so
  vision can physically track the user.
- Add a small local model option to remove the LLM API dependency.
- Extend the voice library beyond the current 12 categories with persona-tuned
  recordings; the `execute_sequence` tool can then call them as ordinary steps.
- Native window wrapper (Tauri / Electron) for the console.
- Multi-user face recognition → personalised persona per detected user.
- Streaming sequence progress (current step + ETA) on the *Control* tab so the
  user can see what the executor is doing mid-routine.

---

## 7. Conclusion

Pip demonstrates that an LLM can sit at the centre of a small cyber-physical system
and produce **useful, observable, safe** behaviour — provided the system around it is
carefully designed. The strict decision priority, the server-side gates, the two-hop
motion path, the explicit `StateGraph`, and the bounded sequence executor were not
decorative choices: each one removes a class of failure that a less careful design
would have left open.

The project's main contributions for the CPS course are:

- A working **three-tier reference architecture** (PC + Pi + ESP32) with a clean HTTP
  contract between tiers and demonstrated fault isolation, now extended with a
  simulated rectangular desk boundary enforced on the ESP32.
- **Three hand-built LangGraph agents** — sensor-decision, chat, and
  movement-planning — that combine a deterministic decision priority with a
  free-form voice-command path and a safety-bounded motion planner. Every run is
  auditable through the decision ring buffer.
- A **bounded multi-step sequence executor** that turns an LLM-authored plan
  (`execute_sequence`) into deterministic, edge-aware motion, with a voice-stop
  bypass and an audit record per step.
- A **privacy-respecting sensor stack** (camera gate, voice gate, motion gate, DND,
  local-only data) that is enforced at the server, not the UI.
- A **complete motor-controller firmware** with watchdog, parameter clamping, a
  rectangular desk boundary, and a serial CLI fallback.
- A **voice pipeline** that keeps live synthesis, the pre-rendered clip library,
  and the offline espeak-ng fallback in lock-step through a single
  `VoiceProfile` recipe, with language-aware voice overrides that can never
  switch a Chinese reply into an English voice.
- A **single-page web console** that makes the whole system demoable without a
  terminal, including live motion position, edge distance, and sequence status.

Beyond the course, Pip is a small but realistic step toward *embodied AI assistants*:
agents that live in the physical world, see their user, and act through motion and
voice rather than through pop-ups. The lessons — strict priority lists, server-side
gates, two-tier fail-safety, plan-then-execute separation — apply to any such
system.

---

*Authors: Group 15, CPS Semester 2. Sub-teams: Backend, LLM, Vision, Motion.
Companion documents: [README.md](../README.md),
[requirement_analysis.md](requirement_analysis.md),
the final presentation slides [CPS_Group_15_presentation.pptx](CPS_Group_15_presentation.pptx)
and the demo video [video/CPS_Group_15_demo.mp4](../video/CPS_Group_15_demo.mp4).*
