# Sequence Executor

The desktop pet's chat agent originally executed **one MCP tool per turn**.
This meant a single user request like *"dance for me"* could only produce one
physical movement — not a coordinated routine. The sequence executor adds a
new `execute_sequence` tool that lets the LLM plan and run **a list of MCP
actions in one uninterruptible burst**.

While a sequence is running:

- Sensor-decision LLM is skipped (`_handle_fusion` returns
  `200 {"msg": "sequence active, decision skipped"}`).
- `/voice` and `/transcribe` return **HTTP 423 Locked**.
- The Pi voice loop sees 423 and silently backs off — no TTS, no error sound.
- **Emergency stop** (edge-danger from `_pi_state`) aborts the sequence and
  forwards `POST /stop {"emergency": true}` to the Pi directly. The sensor
  LLM is not invoked on this path (bypassed for speed and safety).

## Architecture

```
[user]  "dance"
   │
   ▼
[pc/server.py /voice]  ──▶  [pc/agent.py run_chat]
                                 │
                                 ▼
                          [LangGraph: llm → tools → END]
                          llm emits ONE tool_call:
                              execute_sequence(actions=[…6 steps…],
                                              pre_speak=…,
                                              post_speak=…)
                                 │
                                 ▼
                          [pc/tools.py execute_sequence]  ── validates, then ──▶  [pc/sequence.start_sequence]
                                                                                       │
                                                                                       ▼
                                                                            spawns daemon thread
                                                                            _executor_worker(state)
                                                                                       │
                                                                                       ▼
                                                              step 0: tool.invoke(args)
                                                              step 1: tool.invoke(args)
                                                              …
                                                              step 5: tool.invoke(args)
                                                              ─▶ record_decision(steps=…)
```

The LLM is **not** called per step. Steps dispatch directly to the same
tool functions the graph tools node uses (`pc.tools._tools_by_name`),
so a 6-step sequence costs one LLM round-trip plus N tool HTTP calls.

## Files

| File | Change |
|---|---|
| `pc/sequence.py` | **NEW** — singleton state, executor worker, abort, snapshot |
| `pc/tools.py` | Add `execute_sequence` tool + `_tools_by_name` registry |
| `pc/agent.py` | Add section 6 "MULTI-STEP BEHAVIORS" to `CHAT_SYSTEM_PROMPT_TEMPLATE` |
| `pc/server.py` | Gate `_handle_fusion` / `/voice` / `/transcribe`; new `POST /app/sequence/abort` |
| `pc/console.py` | Surface `sequence` in `app_state()` |
| `pc/console_state.py` | Add `steps` kwarg to `record_decision` |
| `pi/voice_loop.py` | Add 423 branch in `chat()` |
| `pc/static/console.html` | Header pill, abort button, decision-row step list |

## Tool contract

`execute_sequence(actions: list[dict], name: str = "", pre_speak: str = "", post_speak: str = "")`

- `actions` — ordered list of step dicts:
  `{tool: <name>, args: {...}, on_error: "abort"|"continue"}`
- Allowed tools inside a sequence:
  `set_expression`, `move_forward`, `move_backward`, `turn_left`,
  `turn_right`, `turn_around`, `stop_robot`, `play_voice`, `robot_speak`.
- Disallowed inside a sequence:
  `emergency_stop` (sequences must not bypass themselves),
  `noop`, `warn_user`, `comfort_user` (sensor-path concepts).
- `name` — short label for the console header pill.
- `pre_speak` — one short English sentence spoken **before** step 0
  (e.g. *"Watch me dance!"*).
- `post_speak` — one short English sentence spoken **after** the last
  step completes cleanly (not on failure).
- `on_error` defaults to `"abort"`; set `"continue"` only when the user
  explicitly wants the sequence to keep going past a failed step.

## Validation (returns `"FAILED: …"`)

- `actions` is a non-empty list
- `1 ≤ len(actions) ≤ SEQUENCE_MAX_STEPS` (env, default 8)
- Each entry is a dict with a valid tool name and a dict `args`
- `on_error` is `"abort"` or `"continue"`
- No `emergency_stop` inside the plan

## Concurrency

Only one sequence at a time. If `start_sequence` is called while another
sequence is `running`, the new call returns
`{"accepted": false, "error": "a sequence is already running"}` and the
tool surfaces `"FAILED: a sequence is already running"` to the LLM.

## Failure modes

| Case | Behavior |
|---|---|
| Edge danger mid-sequence | Sequence aborts at next step boundary; `POST /stop {"emergency":true}` to Pi; `status="aborted", abort_reason="edge_danger"` |
| Manual `/app/sequence/abort` | `_abort_event.set()`; `status="aborted", abort_reason="manual"` |
| Step failure, default `on_error="abort"` | `status="failed", abort_reason="step N: <reason>"`; `post_speak` not played |
| Step failure, per-step `on_error="continue"` | Step marked failed, sequence proceeds |
| Wall-clock timeout | `SEQUENCE_TIMEOUT_SECONDS` (default 90); `status="failed", abort_reason="timeout"` |
| Pi offline | First affected step returns `"FAILED: Pi offline"`, status `"failed"` |

## Tunables (env, server-side only)

| Env var | Default | Purpose |
|---|---|---|
| `SEQUENCE_MAX_STEPS` | `8` | Hard cap on `actions` length |
| `SEQUENCE_TIMEOUT_SECONDS` | `90` | Wall-clock cap from `started_at` |

No user-facing setting is added.

## Decision record

One aggregate row per sequence with `source="chat_sequence"`,
`tool="execute_sequence"`, `path=["llm","sequence_executor", step1, step2, …]`,
plus a `steps` sub-list carrying `{step, tool, args, status, result, latency_ms}`
per entry. Existing `decisions.jsonl` schema is additive.

## Manual abort

`POST /app/sequence/abort` (X-Pet-Secret required, like every other POST)
sets the abort event. The executor breaks at the next step boundary;
already-running tool calls complete. Motors in flight on the Pi are NOT
auto-stopped unless the caller also issues a `/stop`.

## Verification

1. **Happy path — "dance"**: console `/app/simulate` happy face, Pi voice "dance".
   Pill shows `dance 0/6 → … → 6/6`. `decisions.jsonl` row has
   `path` length 8 and `steps` length 6.
2. **Mid-sequence voice lock**: speak "stop" mid-sequence → 423, no TTS, sequence continues.
3. **Mid-sequence sensor skip**: `/app/simulate` mid-sequence → 200
   `msg: "sequence active, decision skipped"`. Dedup/interval untouched.
4. **Edge danger during sequence**: `/pi/upload` with `safety.edge_detected=true`
   → sequence aborts, `POST /stop {emergency:true}` to Pi, status `aborted`.
5. **Manual abort from console**: click pill Stop → status `aborted, reason=manual`.
6. **Step failure abort**: kill Pi, say "dance" → first step fails, status `failed`.
7. **`on_error=continue`**: scripted sequence with `on_error="continue"` runs
   all steps even if some fail.
8. **Max steps**: prompt with 12 actions → `FAILED: actions length 12 exceeds max 8`.
9. **Concurrent sequences**: start "dance", then say "patrol" → second
   `execute_sequence` returns `FAILED: a sequence is already running`.

## Out of scope

- Persistent sequence plans across server restarts.
- Per-step streaming updates to the LLM.
- New Pi firmware or `/move` semantics.
- New endpoints on Pi or firmware.
- Multi-agent orchestration or sub-LLM per step.