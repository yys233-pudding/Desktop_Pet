# PC Console — Architecture and API Contract (v1.0)

> This file is the **single contract baseline** for the console: backend routes, the
> front-end page and the integration hooks all follow it. It covers every item of
> batches 0–3 of the console feature list that the LLM team owns.

## 1. Architecture and file responsibilities

```
Browser http://<PC_IP>:8001/app
        │  (2 s polling GET; POST carries X-Pet-Secret)
        ▼
pc/server.py          Existing FastAPI main service (8001). Includes the console
                      router; calls console_state hooks and gates on the
                      fusion / decision / chat paths
pc/console.py         APIRouter: all /app/* endpoints (§3 of this file)
                      ⚠ Never `import pc.server` at module top level (circular
                      import); handlers import lazily: `from pc import server as srv`
pc/console_state.py   State and policy layer: settings persistence / decision ring
                      buffer / cooldown / DND / persona presets / emotion & usage
                      history JSONL / LLM metrics / log buffer.
                      Imports no pc.* module (dependency direction:
                      server, console → console_state)
pc/static/console.html Single-file dark dashboard (no external CDN, everything inline)
data/                 Runtime data directory (gitignored): settings.json,
                      decisions.jsonl, emotion_history.jsonl, usage_history.jsonl
```

Authentication reuses the existing middleware: **GET is always exempt (read-only
demo); POST must carry `X-Pet-Secret`**. When the page's first POST gets a 401 it
prompts for the secret once, stores it in localStorage (key `pet_secret`) and
attaches it to every later POST.

## 2. Settings structure (data/settings.json)

```json
{
  "move_enabled": true,
  "camera_enabled": true,
  "voice_enabled": true,
  "sit_thresholds_min": {"gentle": 30, "firm": 60, "urgent": 90},
  "reminder_cooldown_min": 10,
  "dnd": {"scheduled": false, "start": "23:00", "end": "07:00", "until_ts": 0},
  "persona": {"preset": "gentle", "pet_name": "Pip"},
  "tts": {"voice": "", "rate": ""}
}
```

Validation rules (implemented in `console_state.update_settings`):
- the three switches are coerced to bool;
- each `sit_thresholds_min` value is clamped to 5–240 and snapped to a multiple of 5
  (matching the 300 s buckets of `_decision_signature`), then sorted ascending and
  assigned to gentle/firm/urgent in that order;
- `reminder_cooldown_min` is clamped to 0–120;
- `dnd.start/end` must be `HH:MM`; `until_ts` is epoch seconds;
- `persona.preset` ∈ {gentle, coach, buddy}; `pet_name` ≤ 20 characters;
- `tts.rate` is empty or matches `^[+-]\d{1,3}%$` (edge-tts format); `tts.voice` ≤ 60 characters.

**Gate semantics** (B1/C2, enforced server-side):
- `move_enabled=false` → movement tools (move_*/turn_*) and movement actions on
  `/app/control` are rejected; `stop` and `emergency_stop` are **always allowed**;
- `camera_enabled=false` → `_build_fusion_state` pins emotion to
  `{"emotion":"neutral","confidence":0,"face_detected":false}` (no camera data
  reaches the LLM);
- `voice_enabled=false` → `/voice`, `/transcribe` and `/app/say` return 403
  `voice disabled`; `_play_action_on_pi` is skipped;
- DND active (`until_ts` in the future, or `scheduled` and the current time inside
  the window, which may cross midnight) → **the sensor path skips the LLM decision**
  (unless `edge_danger=true`; the emergency path is always allowed). User-initiated
  actions (text chat, remote control, read-aloud) are not affected by DND.
- While an LLM sequence is active, sensor decisions and ordinary `/voice`
  requests are paused with HTTP 423. `/transcribe` remains available so a spoken
  stop can still reach `/voice`; explicit stop/emergency-stop speech aborts the
  sequence without another LLM round trip.

## 3. /app/* endpoint contract (all served by pc/console.py)

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/app` | none | Returns `pc/static/console.html` (text/html) |
| GET | `/app/state` | none | Status overview (A1), see below |
| GET | `/app/settings` | none | `{"settings": {...}, "personas": {"gentle": {"label": "Gentle Companion"}, "coach": {"label": "Strict Coach"}, "buddy": {"label": "Sassy Buddy"}}, "dnd_active": bool}` |
| POST | `/app/settings` | secret | body = a **partial patch** of settings (deep merge). Special key `{"dnd_snooze_min": 60}` means "do not disturb for N minutes" (sets until_ts=now+N*60; 0 cancels). `{"motion_safety":{"length_seconds":120,"width_seconds":80}}` first applies the two 1–3600 s simulated-edge half-dimensions to the ESP32, then persists them. Returns `{"code":200,"settings":{...}}`; invalid values → 400 |
| GET | `/app/motion/status` | none | Proxies the Pi/ESP32 heading, signed simulated position, configured boundary and remaining travel time in each robot-relative direction |
| GET | `/app/decisions?limit=50` | none | `{"decisions":[record,...]}`, newest first |
| GET | `/app/chat` | none | `{"history":[{"role","content",...},...]}` (reads server._chat_history) |
| POST | `/app/chat/clear` | secret | Clears history and file, `{"code":200}` |
| POST | `/app/say` | secret | `{"text": "...", "tone": "friendly"}` or `{"preset": "sit_60"}` (preset is one of the 12 play_voice keys; text comes from `_VOICE_TEXT` or the dynamic sitting text). Voice gate applies. Forwards to Pi `/speak` (attaches settings.tts voice/rate only when non-empty; a preset also sends `voice_key` so the Pi can play its pre-rendered clip when text, tone and profile match — see scripts/build_voice_library.py; free text sends no key. No `language` is sent either, so the Pi reads it off the text). Returns `{"code":200,"msg":"ok"}` or 502/403 |
| POST | `/app/control` | secret | `{"action":"forward"\|"backward"\|"left"\|"right"\|"stop"\|"emergency_stop", "duration":2.0, "speed":0.5}`. Movement obeys the move gate; stop/emergency_stop are always allowed. Forwards to Pi `/move` or `/stop`. Also supports B4 expressions: `{"action":"expression","type":"happy"\|"sad"\|"angry"\|"neutral"\|"tired"\|"warning"}` → forwards to Pi `/set_expression` (not subject to the move gate). Records one `source="manual"` decision (tool = the manual action) |
| POST | `/app/sequence/abort` | secret | Aborts the active multi-step sequence and sends an emergency stop to the Pi. Returns the latest sequence snapshot. |
| POST | `/app/simulate` | secret | E1 simulated injection, see below |
| GET | `/app/emotion/history?hours=24` | none | `{"points":[{"ts","emotion","confidence","face_detected"},...]}` (≤ 2000 points) |
| GET | `/app/usage` | none | `{"per_app": {"VSCode": minutes,...}, "timeline":[{"ts","app","continuous_s","today_total_s"},...], "today_total_min": number}` |
| GET | `/app/metrics` | none | F1: `{"calls","failures","avg_latency_ms","prompt_tokens","completion_tokens","by_kind":{...},"last_error","last_ok_ts"}` |
| GET | `/app/effect` | none | D2: `{"total","responded","rate","window_min":5,"events":[{"ts","key","responded","response_type","elapsed_s"},...]}` |
| GET | `/app/logs?limit=200` | none | `{"lines":["10:00:01 INFO ...",...]}`, oldest → newest |
| POST | `/app/health/run` | secret | A6: `{"checks":[{"name":"pi","ok":true,"detail":"...","latency_ms":12},...]}`. Checks: `pi` (GET PI_BASE/ with 3 s timeout), `llm` (minimal invoke, 10 s timeout), `tts` (edge-tts/pyttsx3 importable), `env` (OPENAI_API_KEY / OPENAI_BASE_URL / PET_SECRET not default / PI_BASE_URL) |
| POST | `/app/report` | secret | D3: `{"period":"today"\|"week"}` → feeds usage/emotion/decision statistics to the LLM and generates an English summary in the current persona's voice, `{"code":200,"report":"..."}` (runs inside `srv._agent_lock` via to_thread, 30 s timeout) |
| GET | `/app/export/{kind}` | none | D4: `kind ∈ decisions\|emotion\|usage\|chat`, returns `text/csv` (UTF-8 BOM, Excel-friendly), `Content-Disposition: attachment` |
| POST | `/voice` | secret | (existing endpoint) B6 text chat uses it directly. Body `{"text": "...", "language": "en"\|"zh"}`; `language` is optional (what `/transcribe` recognised — any other value is ignored) and reaches the chat prompt. Returns `{"code":200,"msg","speak_text","dialogue_ended","language","tts":{...},"action":{...}}`, plus `"voice_key"` when the action is `play_voice` with a non-empty message. The response's `language` is that of `speak_text` itself, not of the request |
| POST | `/transcribe` | secret | (existing endpoint) the Pi's audio → text. Body `{"audio": "<base64 WAV>", "sample_rate": 16000}`. Returns `{"code":200,"text","language","confidence":{"no_speech_prob","avg_logprob","compression_ratio"},"rejected"}`. `rejected` is `null`, `"no_speech"` or `"low_confidence"`; whenever it is non-null `text` is `""`, so a hallucinated transcription never reaches the LLM. `language` may be `null` when detection failed. Voice gate applies |

That is 18 routes under `/app/*` plus the reused `POST /voice` and its
recognition counterpart `POST /transcribe`.

### Language (en / zh)

One language travels the whole voice path, and each hop derives it again
instead of trusting the previous one:

1. **Recognition** — `/transcribe` detects the clip's language among
   `STT_LANGUAGES` (en/zh) and returns it, together with the confidence scores
   that decide `rejected`.
2. **Reply** — the Pi passes that language to `/voice`, which adds it to the
   chat prompt ("the current message was recognised as Chinese; reply in
   Chinese"). The response's `language` is read off `speak_text`, because the
   model is asked to comply but never trusted to have done so.
3. **Speech** — the Pi forwards that language to its own `/speak`, which picks
   the profile's voice for it (`edge_voice` / `edge_voice_zh`); a
   console-selected voice that cannot pronounce the language is ignored rather
   than left to mangle it. A request without `language` falls back to the
   language of the text, so older builds keep working.

The wake word follows the same idea: `VOICE_WAKE_PREFIX` holds comma-separated
aliases (`Pip,皮普`), any of which opens a dialogue, and the Pi speaks its own
canned lines ("Yes?" / "嗯？") in the language it heard last.

### GET /app/state response

```json
{
  "ts": 1755672000.0,
  "pi_online": true,  "pi_age_s": 2.1,
  "pc_online": true,  "pc_age_s": 4.0,
  "llm": {"ok": true, "last_ok_ts": 1755671990.0, "last_error": null},
  "fusion": { ...same shape as the fused state fed to the LLM, may be null... },
  "gates": {"move": true, "camera": true, "voice": true},
  "dnd_active": false,
  "settings": { ...full settings... },
  "sequence": {"active": false, "sequence": null}
}
```

`pi_online` = last `/pi/upload` less than 15 s ago; `pc_online` = last `/pc/upload`
less than 30 s ago (the server records `_pi_last_ts/_pc_last_ts`). `llm` comes from
the metrics.

### POST /app/simulate (E1)

Request (all fields optional; quiet defaults otherwise):
```json
{
  "emotion": "sad", "confidence": 0.9, "face_detected": true,
  "edge_danger": false, "obstacle_detected": false,
  "current_app": "YouTube", "continuous_minutes": 65, "today_minutes": 240,
  "user_speaking": false
}
```
Behaviour: builds valid PiData/PCData into `srv._pi_state/_pc_state`, **sets
`srv._last_signature` to None** (forces a decision), calls
`await srv._handle_fusion(source="simulate")` and passes its response through
(including `fusion_state` and `action`). The decision record has `source="simulate"`.

### Decision record structure (ring buffer of 50 + full decisions.jsonl)

```json
{
  "id": 17, "ts": 1755672000.0,
  "source": "sensor" | "chat" | "simulate" | "manual" | "chat_sequence",
  "trigger": "emotion=sad(0.90) app=YouTube sit=65min",
  "tool": "play_voice", "args": {"message": "sit_60"},
  "result": "You've been sitting for an hour...",
  "speak_text": "",
  "path": ["llm", "play_voice", "llm"],
  "latency_ms": 1834,
  "suppressed": false, "suppress_reason": "",
  "note": ""
}
```
`path` is the data source for the E2 state-machine view (the executed node
sequence, llm nodes alternating with tool nodes).
Reminders blocked by the cooldown are still recorded with `suppressed=true`,
`suppress_reason="cooldown sit_60 (412s left)"`, and are **not spoken**.
For `source="chat"`, `trigger` is `User said: "..."`.

## 4. console_state public API (implemented; do not change signatures)

See the module docstring and function docstrings in `pc/console_state.py`. What
integrators need:

- Settings / gates: `get_settings()` `update_settings(patch)` `dnd_snooze(minutes)`
  `is_move_enabled()` `is_camera_enabled()` `is_voice_enabled()` `is_dnd_active()`
  `on_settings_change(cb)` (the server registers: settings change → `_last_signature=None`)
- Persona / thresholds → prompt: `get_prompt_vars()` returns
  `{pet_name, persona_label, persona_style, t_gentle_min/s, t_firm_min/s, t_urgent_min/s}`;
  `sit_voice_text(key)` produces the sit_30/60/90 texts for `play_voice` consistent
  with the current thresholds
- Decisions: `record_decision(source, fusion, action, latency_ms, note, suppressed, suppress_reason)`
  `get_decisions(limit)`; reminder cooldown + effect registration in one call:
  `gate_reminder(action, usage)` → `(allowed, reason)`
  (**sensor/simulate paths only**; chat/manual are user-initiated and never cooled down)
- History: `record_emotion(emotion_dict)` (on Pi/vision upload) `get_emotion_history(hours, max_points)`
  `record_usage(usage_dict, per_app)` (on PC upload) `get_usage_today()`
  `observe_usage(usage_dict)` (D2 evaluation, on PC upload) `get_effect_stats()`
- Metrics: `record_llm_call(kind, latency_ms, ok, usage, error)` (called inside the
  agent's llm node; kind ∈ sensor/chat/report/health) `get_metrics()`
- Logs: `install_log_buffer()` (once at server startup) `get_logs(limit)`
- Export: `export_csv(kind)` → `(filename, csv_text)`, kind ∈ decisions/emotion/usage

## 5. Front-end requirements (pc/static/console.html)

- Single file, no external requests (CSS/JS/icons inline; charts are hand-written
  SVG); dark dashboard style suited to projection; English UI.
- Top bar: pet name + Pi/PC/LLM online indicators + DND badge + secret status.
- Six pages (the shipped layout; the original plan's eight tabs were merged into the
  diary home page): **Diary** (home: the decision stream as a first-person diary with
  the raw tool call as a footnote, suppressed entries greyed out — A1/A2; the sitting
  ring; text chat sharing memory with voice chat plus history/clear/export — B6/A3; the
  three privacy switches — B1; read-aloud with the 12 presets — B5) / **Data** (D1
  usage charts, A5 emotion curve, D2 response rate, F1 metrics, D3 daily/weekly report
  + read-aloud, D4 export) / **Remote** (B2 emergency stop, B3 D-pad + speed/duration,
  B4 six expression buttons, read-aloud box) / **Settings** (C1 threshold sliders +
  cooldown, C2 DND window + snooze one hour, C3 persona + pet name, B8 voice/rate) /
  **Demo** (E1 injection panel with four scenes, E3 one-click demo script, E2
  state-machine view) / **System** (A6 health check, A7 logs).
- Polling: endpoints of the visible tab every 2 s (state/decisions), data charts every
  10 s, logs every 5 s; paused while the page is hidden.
- E2: draw the START→llm⇄tools→END topology in SVG and highlight the actual path
  and tool names from the latest decision's `path`.
- E3 one-click demo: JS runs greeting (/app/say preset=welcome) → long sitting
  (/app/simulate continuous_minutes=95) → comfort (/app/simulate emotion=sad) →
  emergency stop (/app/simulate edge_danger=true), waiting for each response plus
  2 s between steps, with visible progress.
- Every failed POST shows a toast; a 401 opens the secret dialog.

## 6. Explicitly out of scope / deferred

- A4 camera preview (waits for the Vision team's JPEG endpoint), B7 soft movement
  boundary (batch 3 if time allows), F2 native shell, C4 app categories, WebSockets,
  a database, user accounts.
- Privacy: data stays in the local `data/` directory; exports require a manual click;
  the page footer says so.
