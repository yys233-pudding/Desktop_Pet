# One-decision sequence executor

Production chat and sensor decisions now use `pc/array_planner.py`. The legacy
debug preview remains read-only and uses its existing preview format.

## Model contract

The system prompt requires ONLY a legal JSON array:

```json
[
  {"tool": "move_forward", "args": {"duration": 2.0, "speed": 0.8}},
  {"tool": "robot_speak", "args": {"text": "Done.", "tone": "friendly"}}
]
```

One action is still an array. No action is `[]`. No Markdown, explanation,
native tool calls, nested sequences, conditions, or result-variable references.
All arguments must be known when planning. If an action depends on an unknown
measurement, ask the user through a speech tool instead of guessing. Future
result-dependent workflows would require another model decision; this version
does not implement them. Previous execution results are supplied as context.

`parse_plan` validates the WHOLE array before any tool executes: registered
names, exact fields, strict argument types, unknown arguments, step count,
movement ranges and voice keys. Invalid output fails closed, without a repair
LLM call or a hard-coded movement fallback. The provider SDK may retry network
failures; there is only one logical planning decision.

## State and execution

`pc/input_queue.py` reserves the robot while planning and while the sequence is
active. Ordinary `/voice` requests enter a bounded FIFO. Planning for the next
input starts only after the previous sequence finishes. Queued requests return
HTTP 202; a full queue returns HTTP 429. Acceptance is NOT physical completion.

`pc/sequence.py` exposes pending / running / cancelling / completed / failed /
aborted states, current step, results and abort reason through the console's
existing sequence status. Activity remains true until the worker actually exits,
including while a synchronous call is still returning after cancellation.

For each step, the executor uses the existing `_tools_by_name` registry and
`tool.invoke(args)`. Motion waits for its effective duration, then requires
`GET /motion/status` to report `hardware.active_motion == "stop"`. An ACK alone
is insufficient. Speech tools return text, so the executor synchronously sends
it to Pi `/speak`, preserving voice/rate/tone and preset key. That endpoint
returns after playback. Other tools retain their existing completion semantics.

Any failed step, unavailable completion status, safety interruption or deadline
ends the sequence; later steps do not execute. Failure/abort also discards
already buffered inputs so stale movement requests cannot resume unexpectedly.
No automatic retry of physical actions is performed.

## Emergency stop and limitations

Explicit stop requests and the console Emergency Stop bypass the ordinary queue,
invalidate an in-flight model plan, cancel buffered requests and send STOP.
An emergency_stop in a planned array must be the last step. Existing privacy,
edge and hardware protections remain enabled.

Python cannot forcibly terminate an in-flight HTTP/tool call. Ownership is held
until it returns, with an additional STOP after a late return. Network or power
failure can prevent remote stop delivery: this is not a physical safety system.
Existing Pi audio playback is not forcibly killed mid-utterance; remaining
sequence steps are cancelled. Use the web Emergency Stop while speech plays:
microphone sampling pauses during playback to suppress echo, so voice stop is
not guaranteed then. Pi `/speech/status` supplies this playback state.

The queue is in memory and is not persisted/replayed after restart. Run exactly
one PC server worker per robot; multiple workers/PC servers would not share this
lock or queue. Test with wheels raised before allowing real movement.

## Configuration and deployment

Defaults in `.env.example`:

```dotenv
SEQUENCE_MAX_STEPS=8
SEQUENCE_TIMEOUT_SECONDS=60
SEQUENCE_QUEUE_MAX=10
```

The execution deadline begins when the worker starts, not while waiting for the
LLM or for a place in the FIFO. Keep the existing model request timeout.
Update/restart both PC and Pi Python services (including Pi voice_loop).
No ESP32 firmware change is included; firmware must already support the current
V1 STATUS command and report active_motion correctly.

## Smoke test

1. Ask for forward motion followed by an expression and a spoken sentence.
2. During movement, submit a second request; expect 202 and no early dispatch.
3. Verify the second plan starts only after all first-plan steps finish.
4. Repeat and press Emergency Stop; remaining steps and queued requests must not run.
5. Simulate a failed tool/status response; verify no later action is dispatched.
6. Ask for no action; verify `[]` executes no tools.

Automated tests use fake models, tools and hardware responses. Real motor,
speaker, network and model-provider behaviour must still be checked on devices.
