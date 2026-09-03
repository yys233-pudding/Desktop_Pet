# Desktop Pet Robot — Requirement Analysis & Application Scenarios

> **Project**: Group 15 — LLM-Driven Desktop Pet Robot
> **Course**: Cyber-Physical Systems & Embedded Systems (TUM, Semester 2)
> **Document version**: 1.0 (2026-09-03)
> **Scope**: Functional & non-functional requirements, system architecture, decision logic,
> and target application scenarios for the desktop pet companion that monitors sedentary
> screen use and user emotion, and acts on decisions produced by an LLM agent.

---

## 1. Project Background & Motivation

### 1.1 Problem statement

Modern knowledge workers and students spend 6–10 hours per day in front of digital
screens. Two consistent side-effects emerge:

1. **Prolonged sedentary behaviour** — extended motionless sitting increases the risk of
   cardiovascular disease, musculoskeletal disorders, eye strain, and chronic fatigue. Most
   users *know* they should take breaks yet still fail to do so because no tangible,
   immediate cue reaches them while they are focused on work.
2. **Emotions silently accumulate** — fatigue, sadness, anxiety, and stress build up
   without a friendly acknowledgement. Generic phone reminders feel impersonal and are
   easily dismissed or muted.

Desktop applications can detect screen usage, but they cannot see the user or move in the
real world. Wearable devices can sense signals, but require charging and are easy to
ignore. A physical companion on the desk that **sees, speaks, and moves** fills the gap
between software reminders and wearables.

### 1.2 Solution overview

The Group 15 desktop pet is a **small wheel-based robot** carrying a screen and speaker,
sitting next to the user's monitor. It:

- Watches the user through a camera (emotion + face presence, via DeepFace)
- Tracks active screen time from the user's PC (foreground app, continuous minutes)
- Combines all signals into a unified state, ships the state to an **LLM agent** that
  decides *what to do*, and dispatches a single MCP tool call (voice / expression /
  motion / emergency stop) per decision.
- Talks through on-device TTS with a custom rocky-style voice (edge-tts + sox FX, with
  espeak-ng offline fallback).
- Offers a **web console** for the user to override behaviour, tune privacy, simulate
  situations, and review decisions.

The result is a context-aware companion that, instead of sterile pop-ups, reacts with
movement, an expression, and a short spoken sentence — exactly what research has shown to
be more effective than notifications for breaking sedentary habits.

### 1.3 Course context

The system is the integration project for the *Cyber-Physical Systems & Embedded Systems*
course. It crosses three domains:

| Domain                                | Component in this project                  | Owner             |
|---------------------------------------|--------------------------------------------|-------------------|
| LLM decision / agent                  | `pc/agent.py`, `pc/tools.py`               | LLM team          |
| Vision / emotion detection            | `pc/vision/` (DeepFace + Vision adapter)   | Vision team       |
| Motion / hardware                     | `firmware/` (ESP32 + TB6612FNG), Pi server | Motion team       |
| Voice                                 | `voice/` (Whisper STT, edge-tts / espeak)  | LLM team          |
| Web console / observability           | `pc/console.py`, `pc/console_state.py`     | LLM team          |

This document is technology-agnostic at the requirement level and lists the contracts
between the teams.

---

## 2. Stakeholders & Users

| Stakeholder    | Primary concern                                                    |
|----------------|--------------------------------------------------------------------|
| **End user**   | Non-intrusive, helpful reminders; easy opt-out; privacy control   |
| **Office worker / student** | Reliable break alerts; enjoyable companion; minimal distraction |
| **Privacy-conscious user**  | Camera-off mode, voice-off mode, movement-off mode, DND       |
| **Demo visitors / judges**  | Single-page web console for live demonstration                     |
| **Other dev teams (Vision, Motion, Frontend)** | Stable data contract (Vision snapshot, Pi HTTP API), clear error semantics |
| **Course staff** | Reproducible runs, decision logs, reports                       |

---

## 3. Functional Requirements

The system is decomposed into four flows: sensor-driven decisions, voice chat,
manual control, and observability. Each flow lists the **functional requirements** the
implementation must satisfy.

### 3.1 Flow A — Sensor-driven autonomous decision

**FR-A1**. The PC server MUST accept sensor uploads at three endpoints:
- `POST /vision/upload` — standardized camera/emotion snapshots
- `POST /pi/upload` — Raspberry Pi–side sensors (legacy emotion / edge / obstacle)
- `POST /pc/upload` — PC screen-usage data (foreground app, continuous screen time)

**FR-A2**. The server MUST fuse the latest Pi, PC, and Vision signals into a single
"fusion state" JSON object and pass it to the LLM agent along with timestamps for
staleness detection.

**FR-A3**. The LangGraph agent MUST be a hand-built `StateGraph` (no
`create_react_agent` wrapper) with explicit `llm` ⇄ `tools` nodes and conditional edges,
returning exactly one tool call per decision.

**FR-A4**. The agent MUST follow a fixed decision priority on sensor input:
1. `edge_danger == true` → `emergency_stop()`
2. `continuous_time > T_URGENT` (default 90 min) → `play_voice("sit_90")`
3. `continuous_time > T_FIRM` (default 60 min) → `play_voice("sit_60")`
4. `emotion == "sad"` → `play_voice("comfort_sad")`
5. `emotion == "fear"` → `play_voice("comfort_stress")`
6. `emotion == "angry"` → `play_voice("comfort_stress")`
7. `continuous_time > T_GENTLE` (default 30 min) → `play_voice("sit_30")`
8. `emotion == "happy"` → `play_voice("happy_hi")`
9. otherwise → `noop()`

**FR-A5**. The agent MUST prefer `play_voice(<preset>)` over `robot_speak(<text>)` whenever
a preset fits; `robot_speak` is reserved for free-form fallback.

**FR-A6**. The state output to the LLM MUST include:
`device`, `timestamp`, `emotion {emotion, confidence, face_detected}`,
`robot {edge_danger, obstacle_detected, safe_distance_cm}`,
`usage {current_app, continuous_time, today_total}`, and `voice {user_speaking,
last_command}`.

**FR-A7**. A decision gate MUST prevent duplicate LLM calls when the state signature has
not changed and the minimum interval (`LLM_MIN_INTERVAL_SECONDS`, default 30s, 300s for
companion mode) has not elapsed; suppressed decisions are still logged but greyed out.

**FR-A8**. Movement parameters MUST be clamped before forwarding to Pi: `duration ∈
[0.1, 30]` seconds, `speed ∈ [0.0, 1.0]`.

**FR-A9**. On tool failure the agent MUST reflect and try an alternative approach (retry
loop + reflection context), bounded by `LLM_MAX_RETRIES` (default 3) and a 30-second
overall timeout.

### 3.2 Flow B — Voice chat & voice commands

**FR-B1**. Either the PC's microphone or the Pi's microphone MUST be usable as input;
recording supports three modes:
- *Manual* (Enter to start/stop)
- *VAD* (energy-threshold auto-detect)
- *Fixed duration*

**FR-B2**. STT MUST run via local Whisper (`WHISPER_MODEL=tiny|base|small`), and MUST
be the source of truth for transcribed voice text. The PC server exposes `POST
/transcribe` to receive WAV bytes from the Pi.

**FR-B3**. The chat agent (`chat_agent` state machine) MUST maintain rolling
conversation memory (auto-trimmed to prevent token overflow), share history with the
text-chat tab, and persist to `chat_history.json`.

**FR-B4**. Voice output (TTS) MUST run *locally on the hardware*:
- Primary: cloud `edge-tts` + `sox` robot voice effects
- Fallback: offline `espeak-ng` (English voice)
- Hybrid: pre-made WAV library (`play_voice`) plays near-instantly; `rocky_speak`
  synthesises on demand.

**FR-B5**. The TTS path MUST support tone modifiers `normal | friendly | warning`, plus
optional `voice` (edge-tts voice name) and `rate` (`+/-NN%`) overrides from settings.

**FR-B6**. Echo cancellation MUST pause microphone recording during TTS playback.

### 3.3 Flow C — Hardware execution (Pi / ESP32)

**FR-C1**. The hardware endpoint (Pi at `:8000` or ESP32 firmware) MUST expose:
`GET /`, `POST /move`, `POST /stop`, `POST /set_expression`, `POST /speak`,
`POST /warn`, `POST /comfort`.

**FR-C2**. Every `POST` MUST require the `X-Pet-Secret` header; `GET /` is the public
liveness probe.

**FR-C3**. The motor path (`/move`) MUST clamp `duration ∈ [0.1, 30]` and `speed ∈
[0,1]` regardless of caller (defence-in-depth on the Pi side mirrors the PC-side
clamping).

**FR-C4**. `POST /stop` MUST distinguish normal and emergency stops; both MUST clear
the emergency flag, but the emergency path bypasses any cooldown.

**FR-C5**. Expression rendering MUST support `happy | sad | angry | neutral | tired |
warning` and MUST be invalid-name-safe (returns 400 `FAILED:` text, not a crash).

**FR-C6**. ESP32 TB6612FNG firmware MUST use a **separate regulated 5 V motor supply**
on `VM` (never the ESP32 3.3 V pin), honour the same `/move` and `/stop` contract as the
Pi server, and never move on boot — every move is bounded by `duration`.

### 3.4 Flow D — Manual control, observability, privacy

**FR-D1**. The web console (single-file `console.html`, served from `pc/static/`) MUST
expose eight tabs: Overview, Decisions, Chat, Control, Settings, Data, Demo, System.

**FR-D2**. Three privacy gates (`move_enabled`, `camera_enabled`, `voice_enabled`) MUST
be enforced *server-side*, not only in the UI:
- Movement gate intercepts all `move_*`/`turn_*` tools and `/app/control` move actions;
  `stop` and `emergency_stop` always pass.
- Voice gate blocks `/voice`, `/transcribe`, and `/app/say` with HTTP 403.
- Camera gate zeroes the `emotion` field at the fusion layer before it reaches the LLM.

**FR-D3**. Do-Not-Disturb mode (manual `until_ts`, scheduled daily window, or N-minute
snooze) MUST suppress sensor-driven LLM decisions (still logging that they were
suppressed) but MUST still allow `emergency_stop`, manual control, text chat, and
"say"-for-it.

**FR-D4**. All `data/` artefacts (`settings.json`, `decisions.jsonl`,
`emotion_history.jsonl`, `usage_history.jsonl`, `chat_history.json`) MUST remain on the
local machine (already in `.gitignore`); CSV exports MUST occur only on explicit user
click.

**FR-D5**. The console MUST offer:
- A status card grid (A1) and last-decision summary
- A ring buffer of the last 50 decisions (A2)
- A chat history view, clear, and export (A3 / B6)
- Live emotion history curve and screen-usage chart (A5 / D1)
- One-click health probe for Pi, LLM, TTS, env vars (A6) and a tail of recent log
  lines (A7)
- LLM call metrics (latency, prompt / completion tokens, failure counts) (F1)
- Reminder response-rate loop (D2), daily/weekly LLM report (D3), CSV export
  (decisions|emotion|usage|chat) (D4)
- Simulated sensor injection (E1), one-click demo script (E3), state-machine
  visualisation (E2)

### 3.5 Decision matrix (excerpt)

| Trigger                                             | Action                              | Tool call                |
|-----------------------------------------------------|-------------------------------------|--------------------------|
| `robot.edge_danger == true`                         | Stop motors instantly               | `emergency_stop()`       |
| `continuous_time > 5400 s` (90 min)                 | Urgent break voice + warning face   | `play_voice("sit_90")`   |
| `continuous_time > 3600 s` (60 min)                 | Firm break voice + tired face       | `play_voice("sit_60")`   |
| `emotion == "sad"`                                  | Gentle comfort                      | `play_voice("comfort_sad")` |
| `emotion == "fear"` / `"angry"`                     | Calming, deep breath                | `play_voice("comfort_stress")` |
| `continuous_time > 1800 s` (30 min)                 | Gentle stretch                      | `play_voice("sit_30")`   |
| `emotion == "happy"`                                | Cheerful hi                         | `play_voice("happy_hi")` |
| Voice command: "go forward"                         | Move forward 2 s @ 0.8              | `move_forward(2, 0.8)`   |
| Voice command: "紧急停止" / "emergency"              | Stop motors immediately             | `emergency_stop()`       |
| Voice command: "be happy" / "开心点"                | Switch expression                   | `set_expression("happy")` |

---

## 4. Non-Functional Requirements

| ID        | Category                 | Requirement                                                                                                  |
|-----------|--------------------------|--------------------------------------------------------------------------------------------------------------|
| **NFR-1** | Latency                  | Sensor→action latency budget: median ≤ 2 s for `/move`, `/speak`; full decision cycle (upload→tool result) ≤ 5 s for companion mode under `LLM_MIN_INTERVAL_SECONDS=30`. |
| **NFR-2** | Throughput               | Sustain ≥ 1 fusion/second (`VISION_UPLOAD_INTERVAL_SECONDS=1`) on a developer laptop without dropped requests. |
| **NFR-3** | Reliability              | A tool failure MUST produce a `FAILED:` message visible to the agent for reflection, MUST never crash the server, and MUST be bounded by `LLM_AGENT_TIMEOUT_SECONDS=30`. |
| **NFR-4** | Privacy                  | Camera-off path MUST not emit, log, or write emotion data; DND MUST leave the camera running but skip LLM and avoid contacting Pi for non-emergency tools. |
| **NFR-5** | Security                 | All PC↔Pi `POST` requests MUST carry `X-Pet-Secret`; the secret MUST be rotatable via `PET_SECRET` env var and MUST default to a development value clearly labelled. |
| **NFR-6** | Observability            | Decisions (tool, args, latency, gate status), LLM metrics, decision-suppressed logs, and console health checks MUST all be reachable without a CLI. |
| **NFR-7** | Portability              | PC code MUST run on Windows, macOS, Linux (Python 3.11+) with the supplied `venv`. Pi code MUST run on Raspberry Pi OS with `portaudio19-dev`, `espeak-ng`, `sox`, `mpg123`, and ALSA configured for MAX98357A I²S where applicable. |
| **NFR-8** | Determinism             | `LLM_DRY_RUN=true` MUST produce identical, reproducible JSON output across runs. `LLM_PREVIEW_MODE=true` MUST make one real call, print the explanation + first tool call, but MUST NOT execute tools and MUST NOT contact Pi. |
| **NFR-9** | Maintainability         | MCP tool layer (`pc/tools.py`) MUST isolate LLM tool definitions from HTTP and GPIO; the Pi `MoveRequest`/`StopRequest` validation MUST mirror the PC-side clamps. |
| **NFR-10**| Safety                  | `move_*` / `turn_*` tools MUST clamp `duration` to ≤ 30 s on both sides of the wire; tools MUST be idempotent for short-running actions and MUST always be safely stoppable. |
| **NFR-11**| Energy / motor care     | Default PWM (firmware) MUST be low (0.35) for bench testing; the firmware MUST never start motors on boot. |
| **NFR-12**| Internationalisation    | Default system prompt language is English; Chinese voice commands (`前进`, `停`, `紧急停止`, `鼓励我`, …) MUST be recognised too — language is configurable per persona. |

---

## 5. System Architecture & Data Contracts

### 5.1 Layered view

```
┌─────────────────────────────── Layer 4 — Decision (PC) ──────────────────────────────┐
│ LangGraph state machine:  llm ⇄ tools  (decision priority in §3.4)                  │
│ 13 MCP tools:  voice × 2  +  expression  +  move × 5  +  stop × 2  +  warn  +  comfort│
└──────────────────────────────────────┬──────────────────────────────────────────────┘
                                       │  HTTP (X-Pet-Secret)
┌──────────────────────────── Layer 3 — Hardware executor (Pi / ESP32) ───────────────┐
│ /move · /stop · /speak (edge-tts + sox / espeak) · /set_expression · /warn · /comfort│
└─────────────────────────────┬─────────────────────────────┬─────────────────────────┘
                              │                             │
┌────────────── Layer 2a — Vision ───────────────┐  ┌── Layer 2b — PC usage ──┐
│ DeepFace → latest snapshot JSON (schema v1) →  │  │ pc_client polls foreground│
│ vision_adapter → POST /vision/upload           │  │ app, posts /pc/upload    │
└────────────────────────────────────────────────┘  └──────────────────────────┘
                                       │
┌────────── Layer 1 — User / desktop ──────────┐
│ Camera (USB/built-in), motors (TB6612FNG),    │
│ speaker (MAX98357A I²S), screen, microphones  │
└──────────────────────────────────────────────-┘
```

### 5.2 Decision-flow contract

```
1. Sensor sources POST → pc/server.py (`/vision/upload`, `/pi/upload`, `/pc/upload`)
2. _build_fusion_state() → unified JSON, emotion zeroed if camera gate off
3. _handle_fusion()
     • state-deduplication (skip if signature unchanged)
     • decision gate (LLM_MIN_INTERVAL_SECONDS + signature change)
     • dispatch by mode: dry_run | preview | normal
4. run_agent() → exactly one tool call
5. _play_action_on_pi() → POST to Pi with auth header (only when tool is a hardware
   or voice action and voice/move gate permits)
6. result returned to caller
```

### 5.3 Vision snapshot contract (schema v1)

```
{
  schema_version: 1,
  source: "<camera id>",
  captured_at: <unix seconds>,
  sequence: <monotonic int>,
  face_detected: bool,
  dominant_emotion: "happy" | "sad" | "angry" | "neutral" | "fear" | "disgust" | "surprise" | null,
  confidence: 0.0..1.0,
  emotions: { happy: %, sad: %, ... }   // DeepFace native 7-class
  observation_window_s: float,
  detector_status: "ok" | "no_face" | "camera_error" | "detector_error",
  error_message?: string
}
```

The PC server normalises any caller to this shape before fusion. `face_detected=false`
or `detector_status != "ok"` yields the legacy fallback `{"emotion":"neutral",
"confidence":0,"face_detected":false}` so the LLM doesn't act on stale data.

### 5.4 Pi HTTP contract

```
POST /move       {direction: forward|backward|left|right, duration: 0.1..30, speed: 0..1}
POST /stop       {emergency: bool}
POST /set_expression {type: happy|sad|angry|neutral|tired|warning}
POST /speak      {text: ≤500 chars, tone: normal|friendly|warning, voice?: string, rate?: ±NN%}
POST /warn       {level: low|medium|high}
POST /comfort    {emotion: sad|stressed}
GET  /
```

All `POST` requests require `X-Pet-Secret`. The Pi motor endpoints are stub implementations
in the current Pi code, ready for the Motion team to wire into GPIO.

### 5.5 LLM agent contract

- Public interface: `run_agent(state) -> {tool, args, result, path, speak_text}` and
  `run_chat(text, history, state) -> {...}`.
- Tool failure contract: any tool returns `"FAILED: <reason>"` on error; the agent loop
  treats this the same as a `ToolMessage` and reflects before retrying.
- Decision record (ring buffer, ≤50): `{"ts","tool","args","source","gated_by","path",
  "latency_ms","speak_text"}` plus the fusion snapshot used.

---

## 6. Privacy, Safety & Trust Design

- **Camera gate**: When off, no emotion data leaves the camera-side process — the
  fusion layer substitutes the neutral-fallback before any decision happens.
- **Voice gate**: When off, the server rejects `/voice`, `/transcribe`, and `/app/say`
  with 403. Pi-side TTS that *would* still play on user request is suppressed because
  the PC never forwards the request.
- **Movement gate**: When off, `move_*` / `turn_*` tools return `FAILED: movement
  disabled by privacy switch`; `stop_robot` and `emergency_stop` are always allowed (the
  user must always be able to halt the robot).
- **Do-Not-Disturb**: Manual `until_ts`, scheduled window, or N-minute snooze. Sensor
  path skips the LLM entirely; emergency path remains active. Manual chat and remote
  control still work — the user can still talk to the robot.
- **Auth**: `X-Pet-Secret` default `desktop-pet-dev-secret-2026` (clearly labelled as
  development default); productions deploys rotate via `PET_SECRET`. All `POST` traffic
  between PC and Pi is gated by this secret.
- **Echo cancellation**: Mic recording pauses during TTS playback to prevent the robot
  from "talking to itself".
- **Parameter clamping**: `duration ∈ [0.1, 30]` s, `speed ∈ [0, 1]`, plus emergency
  override, ensure a runaway LLM cannot command unbounded motion.
- **Firmware safety**: ESP32 firmware uses an external regulated 5 V motor supply
  (TB6612FNG absolute max), never the ESP32 3.3 V; firmware never moves on boot, and
  `/stop` is always available.

---

## 7. Configuration & Tuning

Selected environment knobs (full list in `.env.example`):

| Variable                          | Purpose                                                    | Default                  |
|-----------------------------------|------------------------------------------------------------|--------------------------|
| `LLM_MIN_INTERVAL_SECONDS`        | Minimum gap between LLM decisions                          | 30 (dev), 300 (companion)|
| `LLM_AGENT_TIMEOUT_SECONDS`       | Hard timeout per agent run                                 | 30                       |
| `LLM_MAX_RETRIES`                 | Reflection / retry budget                                  | 3                        |
| `VISION_ANALYSIS_INTERVAL_SECONDS`| DeepFace analysis cadence                                  | 0.75                     |
| `VISION_OBSERVATION_WINDOW_SECONDS`| Smoothing window in face/emotion history                | 5                        |
| `PC_USAGE_IDLE_AFTER_SECONDS`     | Pause accumulation when keyboard/mouse idle                | 60                       |
| `WHISPER_MODEL`                   | `tiny | base | small`                                     | `base`                   |
| `TTS_VOICE`                       | edge-tts voice name                                        | `en-US-GuyNeural`        |
| `PET_SECRET`                      | Shared secret header value                                 | (rotatable env var)      |
| `sit_thresholds_min`              | Gentle/firm/urgent thresholds (minutes)                    | 30 / 60 / 90             |
| `reminder_cooldown_min`           | Cooldown between identical reminders                       | 10                       |
| `persona.preset`                  | Persona preset (`gentle | coach | buddy`)                  | `gentle`                 |

---

## 8. Application Scenarios

The desktop pet is positioned as a **personalised, physical context-aware
companion**. Below are the priority use cases the design supports today, plus
candidate scenarios for future development.

### 8.1 Student long-study companion (primary scenario)

**Situation**: A university student writes a thesis for several hours in front of the
monitor. They lose track of time and their lower back starts to ache.

**Pipeline**:
1. `pc_client` reports the foreground window (Word/Latex) is active for 30 min.
2. Camera detects neutral / tired expression.
3. After 30 min continuous, fusion triggers the agent → `play_voice("sit_30")` →
   pre-recorded *stretch* message plays and the screen switches to a *tired*
   expression.
4. After 60 min → `play_voice("sit_60")` with a firmer break reminder.
5. After 90 min → `play_voice("sit_90")` plus `set_expression("warning")`.

**Value delivered**: A non-visual-channel nudge (audio + movement) breaks focus loops
more reliably than OS notifications. The student regains 5–10 productive minutes per
hour by avoiding end-of-session back pain.

### 8.2 Office worker wellness & break coach

**Situation**: A knowledge worker spends the entire day in video calls and spreadsheets.
Their manager wants them to remember to drink water, rest their eyes, and stand up
briefly.

**Pipeline**: The pet issues preset voice lines (`drink_water`, `eye_care`, `sit_30`)
on the configured cadence, supplemented by gentle motion (turns slightly, lights up
the screen face). DND scheduled for nightly hours prevents disruption during protected
deep-work blocks.

**Value delivered**: Ergonomic micro-habits without adding another app to the user's
notification tray.

### 8.3 Mental health companion — emotion-first response

**Situation**: A user looks visibly sad or stressed after reading bad news.

**Pipeline**:
1. DeepFace returns `dominant_emotion=sad` with `confidence > 0.6`.
2. Fusion state includes the sadness reading and short ambient context.
3. Agent calls `play_voice("comfort_sad")` (warm tone) and sets the *sad* face.
4. Conversation history available: the user can press-to-talk to ask *why is the pet
   sad with me?* and the chat agent responds in the same persona (with rolling
   memory).

**Value delivered**: Acknowledgement matters before advice. A non-judgmental companion
that *sees* sadness without demanding the user open an app.

### 8.4 Child / family companion playmate

**Situation**: A child uses the computer for school work; the pet keeps them company.

**Pipeline**: Voice chat in English/Chinese; expression changes follow user input;
pet has a friendly `buddy` persona. Parents can flip the camera gate off for privacy.

**Value delivered**: A safe, simple companion with no internet content exposure and
no screen-time escalation risk — physical, not algorithmic.

### 8.5 Accessibility assistant

**Situation**: A user with limited mobility or visual impairment wants reminders that
don't require looking at the screen.

**Pipeline**: Voice-first interaction (Whisper STT + edge-tts TTS), audible reminders
with tone-modulated timbre, and an emergency-stop voice command always responsive.

**Value delivered**: Multi-modal reminders reach users that notifications alone miss.

### 8.6 Smart office / productivity research lab

**Situation**: A research team wants to study whether physical companion cues change
sedentary behaviour in a real workspace.

**Pipeline**: The console exports decisions, emotion history, and usage timelines as
CSV; the daily / weekly LLM report summarises behaviour; researchers set personas and
cooldowns to A/B-test intervention styles.

**Value delivered**: Reproducible, exportable, observable — a deployable research
instrument rather than a closed consumer toy.

### 8.7 Customer-service / kiosk mascot (future extension)

**Situation**: A retail kiosk or showroom wants a small mascot that greets visitors,
draws attention, and reacts to their expressions (smile → greet, frown → call staff).

**Pipeline**: Same fusion + decision pipeline, hardened for unattended use, with
persona switched to `buddy` and explicit *demo* mode from the control tab.

**Status**: Speculative. Today it is feasible in dry-run + preview modes; production
deployment would require stronger OPSEC and rate limiting on the LLM endpoint.

### 8.8 Elderly care & fall-prevention coach (future extension)

**Situation**: An older adult uses the pet as a daily companion at home; the camera
also watches for signs of distress (long static posture, repeated sad emotion).

**Pipeline**: Same emotion/screen-time pipeline with longer thresholds; future work
could add IoT integration (e.g., alert family members when stress signals persist).

**Status**: Speculative; would require regulatory and privacy review (health-adjacent
device).

### 8.9 Educational lab for LLM-agent experimentation

**Situation**: A teaching lab wants a tangible, observable substrate to demonstrate
LangGraph agents, tool routing, reflection, and decision gating.

**Pipeline**: `LLM_DRY_RUN` for reproducible benchmarks; `LLM_PREVIEW_MODE` for
live demos with one LLM call; normal mode for full agent execution; the *Demo* tab
and the state-machine visualisation make agent behaviour inspectable in real time.

**Value delivered**: Cuts setup time for agent tutorials — students can change one
switch and see the effect.

---

## 9. Acceptance Criteria

A release of the system is considered acceptance-ready when **all** of the following
hold:

1. **Decision correctness** — Given a static test fixture of fusion states (§5.3) and
   a stubbed LLM that returns each priority tool call exactly once, the agent invokes
   every priority in §3.4 in the documented order (`tests/test_gating.py`).
2. **Tool-call determinism** — A recorded fusion state that is *identical* within
   `LLM_MIN_INTERVAL_SECONDS` results in a *gated* decision (`gated_by="cooldown"` or
   `gated_by="signature"`), never a duplicate LLM invocation.
3. **Privacy gates** — With `move_enabled=false`, every `move_*` / `turn_*` tool
   returns `FAILED: movement disabled`; with `camera_enabled=false`, no `emotion.*`
   field is forwarded to the LLM and no emotion record is appended to
   `emotion_history.jsonl`; with `voice_enabled=false`, `/voice` returns 403.
4. **DND semantics** — During DND, sensor uploads do not call `run_agent` (verified by
   metric counter); however, an injection with `edge_danger=true` is forwarded to
   `emergency_stop` without delay.
5. **Latency budget** — P50 sensor→action latency in companion mode
   (`LLM_MIN_INTERVAL_SECONDS=300`) is under 5 s including one LLM round-trip;
   voice chat reply (STT → agent → `/speak`) is under 4 s for short replies.
6. **Failure containment** — When the Pi is unreachable, all hardware tools return
   `FAILED: Pi offline`; the LLM is fed that failure in the next iteration and may
   pick `noop` or `play_voice` accordingly; the server process never exits.
7. **Auth enforcement** — Every Pi endpoint rejects `POST` without a valid
   `X-Pet-Secret`; the secret can be rotated via the env var without code changes.
8. **Console parity** — The eight console tabs render without external CDN / build
   step and accept changes to all three privacy gates, persona, DND, and TTS settings
   in a single round-trip that persists across server restarts.
9. **Safety clamps** — Direct HTTP requests with `duration=99` or `speed=2` are
   clamped by both the PC and the Pi to the safe range; an attempted run-away motor
   command never reaches the GPIO layer.
10. **Reproducibility** — `LLM_DRY_RUN=true` produces byte-identical output for the
    same fixture; the exported decision CSV can be replayed through the simulator to
    recreate the same decisions (modulo LLM stochasticity).

---

## 10. Known Limitations & Future Work

| Area                         | Limitation today                                                | Planned next step                          |
|------------------------------|-----------------------------------------------------------------|--------------------------------------------|
| Live camera preview (A4)     | Awaiting the Vision team's latest-frame JPEG endpoint           | Wire `/vision/preview` once available      |
| Soft movement boundary (B7)  | Robot can roll off the desk                                      | Add virtual wall + IR/ultrasonic edge sensor |
| Native window shell (F2)     | Web console only                                                | Optional Tauri/Electron wrapper            |
| Per-app usage policy (C4)    | All foreground apps are counted the same                         | Configurable allow/deny app list           |
| Health & safety rules        | No formal verification of safe motion trajectories              | Formalise constraints in agent prompt      |
| Multi-user support           | One persona per device                                           | Face recognition → personalised persona    |
| Long-term storage            | Local JSONL on disk                                               | Optional encrypted cloud sync              |

---

## 11. Glossary

- **Pet** / **Robot** — The wheel-based desktop device (Raspberry Pi or ESP32 running
  the agreed `/move`, `/stop`, `/speak`, `/set_expression` interface).
- **PC brain** — The PC service that runs the LLM agent (`pc/server.py`,
  `pc/agent.py`).
- **Fusion state** — The single JSON object built from Pi + PC + Vision inputs that the
  agent consumes.
- **MCP tool** — A function decorated with `@tool` in `pc/tools.py`, callable by the
  LLM. Each is mapped 1-to-1 to a behaviour (voice, expression, motion, stop, warn,
  comfort).
- **Decision gate** — The PC-side filter (signature change + min-interval) that
  decides whether to invoke the LLM.
- **Persona** — A preset style block (`gentle | coach | buddy`) prepended to the
  system prompt.
- **DND** — Do-Not-Disturb: suppresses non-emergency sensor-driven decisions.
- **Snapshot** — A standardised Vision JSON (schema v1) that carries one emotion
  observation with metadata.

---

*End of document — Version 1.0, 2026-09-03. Owners: LLM team, with input from the
Vision, Motion, and Frontend sub-teams.*
