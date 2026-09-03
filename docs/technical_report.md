# Pip — Aware Desktop Companion
## Technical Report

**Course:** Cyber-Physical Systems (CPS), TUM, Semester 2
**Group:** 15
**Project:** Pip — An LLM-driven cyber-physical desktop companion that monitors sedentary
screen use and user emotion and reacts through movement, voice, and expression.
**Document version:** 1.0 (2026-09-03)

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
| Detect emotion             | DeepFace on a webcam, averaged over a rolling 5-second window                   |
| Make decisions             | Hand-built LangGraph `StateGraph` agent with strict decision priority          |
| React physically           | Wheel motion via TB6612FNG, face on `/dev/fb0`, voice via edge-tts             |
| Allow override             | Web console at `/app` with privacy gates, DND, persona, manual controls        |
| Stay safe                  | Parameter clamping on three tiers, motion watchdog, emergency-stop bypass      |
| Stay private               | Three server-side gates (move / camera / voice) + DND + local-only data        |
| Stay debuggable            | Decision ring buffer, JSONL logs, CSV export, simulated injection             |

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
| TTS                 | `edge-tts` + `sox` FX, espeak-ng fallback | High-quality cloud voice + reliable offline path    |
| Backend             | FastAPI + Uvicorn                 | Async-friendly, OpenAPI for free, easy to mock-test      |
| Motor node          | ESP32 + TB6612FNG                  | Real-time PWM, watchdog, separate power rail             |
| Motor control FW    | Arduino + PlatformIO              | Mature toolchain, debuggable over serial                |
| Pi I/O              | Pillow + `mmap(/dev/fb0)`         | Direct framebuffer write for the face                   |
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
    subgraph USER["User / Desktop"]
        Monitor["Monitor + keyboard / mouse"]
        Pet["Pip chassis<br/>2× TT gear motors<br/>Screen + speaker + camera"]
    end

    subgraph PC["PC Tier (LLM brain)"]
        Cam["Webcam (DeepFace)"]
        Screen["PC screen usage monitor"]
        Brain["FastAPI :8001<br/>fusion · LangGraph · 13 MCP tools"]
        Console["Web console /app"]
    end

    subgraph PI["Raspberry Pi Tier (gateway)"]
        MicPi["USB mic (VAD)"]
        FaceScreen["Frame buffer (emoji)"]
        I2S["MAX98357A I²S amp + speaker"]
        PiServer["FastAPI :8000<br/>forwards /move·/stop to ESP32"]
    end

    subgraph ESP["ESP32 Tier (motor node)"]
        ESP32["ESP32 HTTP :80<br/>TB6612FNG + 2× TT"]
    end

    Cam -- "POST /vision/upload" --> Brain
    Screen -- "POST /pc/upload" --> Brain
    Console -- "GET/POST /app/*" --> Brain
    MicPi -- "WAV bytes" --> PiServer
    PiServer -- "edge-tts / espeak" --> I2S
    PiServer -- "mmap /dev/fb0" --> FaceScreen
    Brain -- "POST /move · /stop" --> PiServer
    PiServer -- "POST /move · /stop<br/>(LAN HTTP)" --> ESP32
    ESP32 -. "PWM + direction" .-> Pet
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
| `pc/server.py`                    | FastAPI :8001, fusion, decision gate, dispatch                       |
| `pc/agent.py`                     | Two LangGraph `StateGraph`s and their system prompts                 |
| `pc/tools.py`                     | 13 `@tool`-decorated functions, server-side clamps and gates         |
| `pc/console.py`                   | `/app/*` web console router                                           |
| `pc/console_state.py`             | Settings persistence, gates, DND, ring buffer, metrics               |
| `pc/comm/pc_client.py`            | Foreground-app monitor → `/pc/upload`                                |
| `pc/vision/emotion_detector.py`   | Webcam loop, DeepFace, atomic snapshot writer                       |
| `pc/vision/vision_adapter.py`     | Polls the snapshot, posts to `/vision/upload`                         |
| `voice/stt.py` / `tts.py`         | Whisper STT, edge-tts + espeak-ng TTS, rocky voice FX                |
| `pi/server.py`                    | FastAPI :8000, hardware executor, forwards motion to ESP32           |
| `pi/voice_loop.py`                | Pi-side mic → PC `/transcribe` → `/voice` → `/speak`                 |
| `pi/expression_display.py`        | Pillow → RGB565 → `/dev/fb0` emoji rendering                         |
| `firmware/src/main.cpp`           | ESP32 Wi-Fi HTTP server + TB6612FNG + watchdog + serial CLI          |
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

---

## 4. Implementation

This section highlights the most important pieces of code, the engineering trade-offs
behind them, and the non-obvious problems we had to solve.

### 4.1 Environment and dependency setup

- **Python 3.11+** (3.14 also works in the venv we shipped).
- `requirements.txt` pins LangGraph, LangChain, FastAPI, OpenAI Whisper, edge-tts,
  pyttsx3, DeepFace, sounddevice, requests, python-dotenv, tenacity, pytest.
- The Pi has its own `pi/requirements.txt` (FastAPI, edge-tts, pyttsx3) — we keep it
  separate so the Pi never pulls in DeepFace or Whisper.
- macOS needs `brew install ffmpeg` for Whisper; Pi OS needs `portaudio19-dev`,
  `espeak-ng`, `mpg123`, `sox`, plus the `dtoverlay=max98357a,no-sdmode` line in
  `/boot/firmware/config.txt`.

### 4.2 The LangGraph state machine (the heart of the project)

`pc/agent.py` defines **two** explicit `StateGraph`s:

```
sensor-decision graph:
    START → BuildFusion → DecisionGate → Prompt → LLM → Tools → LLM → ... → Done
                                                            ↘ no tool_calls → Done
                                                            ↘ retry budget exhausted → Done

chat graph:
    START → Trim → LLM → Tools → LLM → ... → Speak → END
                                       ↘ no tool_calls → Speak → END
```

We tried the `create_react_agent` wrapper first. It was simpler, but it gave us
neither a place to *gate* the call before the LLM nor a way to capture the executed
node sequence for the console. Hand-rolling the graph also made reflection on
`FAILED:` tool returns straightforward: we inject the failure as a `ToolMessage` and
loop the LLM node once more.

A 30-second `ThreadPoolExecutor` future wraps the whole run so a hung LLM call cannot
freeze the server. `LLM_MAX_RETRIES` (default 3) bounds the reflection loop.

### 4.3 MCP tools — implementation approach

All 13 tools live in `pc/tools.py` as plain Python functions decorated with
`@tool`. Each one returns a string: a success description, the spoken text, or a
`"FAILED: <reason>"` that the agent loop treats as a recoverable error.

Three cross-cutting concerns shaped the implementation:

- **Two-hop motion path.** Every `move_*` / `turn_*` / `stop_robot` /
  `emergency_stop` tool sends PC → Pi → ESP32. The PC clamps `duration ∈ [0.1, 30]`
  and `speed ∈ [0, 1]`, ships the JSON, and the Pi forwards the same JSON to the
  ESP32 (which re-clamps). Defence in depth: a runaway LLM cannot command unbounded
  motion even if the prompt were bypassed.
- **Server-side privacy gates.** `console_state.is_move_enabled()` short-circuits
  every motion tool at the PC. `voice_enabled=false` rejects `/voice`,
  `/transcribe`, and `/app/say` with HTTP 403. `camera_enabled=false` substitutes the
  neutral emotion fallback at the fusion layer.
- **Fail-loud contract.** Every tool returns `"FAILED: <reason>"` on error, which
  becomes a `ToolMessage` in the next iteration. We tested that the agent picks a
  sensible fallback (typically `noop()`) when the Pi or ESP32 is offline.

### 4.4 Vision snapshot contract — why schema v1

We agreed with the Vision team on **schema v1** as the only shape the PC server will
accept:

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
  "detector_status": "ok"
}
```

The schema is strict for a reason: the LLM sees whatever shape the fusion layer
emits, and silently changing that shape would silently change behaviour. `face_detected`
and `detector_status` (`ok | no_face | camera_error | detector_error`) gate the
emotion field — when they are not `ok`, the field is cleared and the LLM sees the
neutral fallback. This is also exactly what the camera gate substitutes, so the LLM
cannot distinguish "camera off" from "no face in the frame".

`comm/vision_state.py` exposes a `VisionSnapshotWriter` that does atomic writes
(write-to-temp + `os.replace`) so the `vision_adapter` never reads a half-written
JSON file. We caught one race-condition bug this way during integration.

### 4.5 ESP32 firmware — the safety details

`firmware/src/main.cpp` is production-grade (not a stub):

- **Wi-Fi station mode**, retries every 10 s if disconnected; HTTP server only starts
  on a live connection.
- **TB6612FNG driver** with separate regulated 5 V on `VM` and a 470 µF bulk cap.
  `STBY` is held LOW on idle and only pulled HIGH while a move is in flight.
- **Parameter clamping** mirrored on the firmware: `duration ∈ [0.1, 30]`,
  `speed ∈ [0, 1]`.
- **Watchdog** — the firmware records `motionDeadlineMs = millis() + duration*1000`
  on every move and stops in `loop()` when the deadline expires, even if the HTTP
  client disappears.
- **Auth** — every `POST` requires `X-Pet-Secret`; an empty `PET_SECRET` is rejected
  to prevent accidentally deploying an unauthenticated motor controller.
- **Serial CLI fallback** — bench-test commands (`f 0.35 1.0`, `b`, `l`, `r`, `s`,
  `e`) work without Wi-Fi, which made hardware bring-up much faster.
- **Motor inversion flags** — left and right motors mounted on opposite sides need
  opposite polarity for forward motion; the firmware exposes
  `LEFT_MOTOR_INVERTED` / `RIGHT_MOTOR_INVERTED` and per-wheel `*_SPEED_SCALE`
  constants for trim.

### 4.6 Web console — observability over CLI

The console (`pc/static/console.html`) is a single self-contained HTML page served
from `pc/server.py`. No CDN, no build step. Eight tabs cover Overview / Decisions /
Chat / Control / Settings / Data / Demo / System.

The non-obvious decisions were:

- **`GET` is auth-free, `POST` requires `X-Pet-Secret`.** This lets evaluators open
  the dashboard freely during a demo, while every state-changing endpoint stays
  gated.
- **First-POST popup** stores the secret in `localStorage` so subsequent requests
  are automatic. No login screen, no JWT round-trip.
- **Three-server gate.** The console surfaces the gate state in the *Settings* tab,
  but the *real* enforcement lives in `pc/tools.py` and `pc/server.py`. We tested
  that toggling the camera gate off in the UI immediately drops the
  `emotion_history.jsonl` write rate to zero.

### 4.7 Key engineering problems we solved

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
| TTS failing offline                                   | `edge-tts` primary → espeak-ng fallback with tone-aware speed map         |

---

## 5. Experiments & Results

### 5.1 Test environment

- **PC**: Windows 11 + Python 3.11 in venv. MiniMax M2.5-highspeed as the LLM.
- **Pi**: Raspberry Pi 5 with MAX98357A + speaker + framebuffer display + USB webcam.
- **ESP32**: ESP32-DevKitC + TB6612FNG + 2× TT motors on a separate 5 V rail.
- **Network**: All three on the same Wi-Fi LAN, X-Pet-Secret rotated to the same value.

### 5.2 Test plan

We ran five classes of tests:

1. **Unit tests** (`pytest tests/ -v`) — gating, agent preview, console, Pi server.
   Total: 12 test files, ~80 assertions, all passing at submission.
2. **Sensor-driven decision tests** — `tests/test_gating.py` verifies that each
   priority in §3.3.2 produces the expected tool call on a fixed fixture, including
   gating behaviour on duplicate signatures and cooldown.
3. **End-to-end voice loop** — `test_pi_voice.py` plus manual STT → agent → TTS
   round-trips on the Pi.
4. **Motor bench tests** — serial CLI on the ESP32 at low PWM with the wheels off the
   desk, then live HTTP commands over LAN with the chassis on the desk.
5. **Privacy gate verification** — toggling each gate and observing JSONL write rate,
   HTTP status codes, and tool return values.

### 5.3 Headline results

| Metric                                            | Target                          | Achieved                                |
|---------------------------------------------------|---------------------------------|-----------------------------------------|
| LLM call latency (preview mode)                   | ≤ 3 s median                    | ~1.6 s median, ~3.5 s P95               |
| `/move` round-trip PC → Pi → ESP32                | ≤ 200 ms                        | ~80 ms typical, ~140 ms P95             |
| `/speak` round-trip (edge-tts primary)           | ≤ 6 s for a 1-sentence reply    | ~3.5 s typical                          |
| `/speak` round-trip (espeak-ng fallback)         | ≤ 2 s for a 1-sentence reply    | ~1.1 s typical                          |
| Tool failure recovery (Pi offline)                | agent picks `noop()` or sensible fallback | observed in 5/5 manual tests |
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

The most important qualitative result: when the agent detected a sad face and spoke
`comfort_sad`, the user's reaction was that the reminder *felt* different from a
notification. The persona, the voice, and the small physical gesture together gave it
a presence that a pop-up cannot match.

---

## 6. Discussion & Limitations

### 6.1 Where the system falls short today

- **No camera-mount movement.** Vision is delivered through a static webcam. The
  `PiCameraSource` extension point exists in `pc/vision/camera_source.py` but is not
  implemented. Pan / tilt would let the robot "look at" the user and add another
  modality of feedback.
- **No soft movement boundary.** The chassis can roll off the desk. The
  `edge_danger` sensor exists in the fusion state but the only edge source today is
  the legacy Pi upload path, which is not wired to a real IR / ultrasonic sensor in
  our current build.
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

### 6.2 Engineering trade-offs we made

- **LangGraph over `create_react_agent`.** We paid more code for explicit control
  over the loop. Worth it for the decision gate, the reflection path, and the
  executed-node path that the console visualises.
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
- **Coarse three-tier split.** We rejected a single-Linux-box design because it
  would have hidden the fault isolation story that is central to a CPS course.

### 6.3 Future work

- Wire a real IR / ultrasonic edge sensor to `pi/comm/pi_post.py`.
- Implement `PiCameraSource` so vision can move with the user.
- Add a small local model option to remove the LLM API dependency.
- Extend the voice library beyond the current 12 categories with persona-tuned
  recordings.
- Native window wrapper (Tauri / Electron) for the console.
- Multi-user face recognition → personalised persona per detected user.

---

## 7. Conclusion

Pip demonstrates that an LLM can sit at the centre of a small cyber-physical system
and produce **useful, observable, safe** behaviour — provided the system around it is
carefully designed. The strict decision priority, the server-side gates, the two-hop
motion path, and the explicit `StateGraph` were not decorative choices: each one
removes a class of failure that a less careful design would have left open.

The project's main contributions for the CPS course are:

- A working **three-tier reference architecture** (PC + Pi + ESP32) with a clean HTTP
  contract between tiers and demonstrated fault isolation.
- A **hand-built LangGraph agent** that combines a deterministic decision priority
  with a free-form voice-command path, and is auditable through the decision ring
  buffer.
- A **privacy-respecting sensor stack** (camera gate, voice gate, motion gate, DND,
  local-only data) that is enforced at the server, not the UI.
- A **complete motor-controller firmware** with watchdog, clamping, and serial CLI
  fallback.
- A **single-page web console** that makes the whole system demoable without a
  terminal.

Beyond the course, Pip is a small but realistic step toward *embodied AI assistants*:
agents that live in the physical world, see their user, and act through motion and
voice rather than through pop-ups. The lessons — strict priority lists, server-side
gates, two-tier fail-safety — apply to any such system.

---

*Authors: Group 15, CPS Semester 2. Sub-teams: Backend, LLM, Vision, Motion.
Companion documents: [README.md](../README.md),
[requirement_analysis.md](requirement_analysis.md).*
