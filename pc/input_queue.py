"""Robot-global FIFO; reservation covers planning AND physical completion."""
import asyncio
import os
import uuid
from collections import deque

_pending = deque()
_worker = None
_current = None
_generation = 0
MAX_PENDING = max(1, int(os.getenv('SEQUENCE_QUEUE_MAX', '10')))


def busy():
    return _worker is not None and not _worker.done()


def snapshot():
    return {'busy': busy(), 'current_input': _current,
            'queued': len(_pending), 'capacity': MAX_PENDING}


def cancel_pending():
    global _generation
    _generation += 1
    while _pending:
        _, _, future, _ = _pending.popleft()
        if not future.done():
            future.set_result(None)


async def submit(callback):
    global _worker
    from pc import sequence
    if len(_pending) >= MAX_PENDING:
        return {'full': True}
    worker_busy = busy()
    was_busy = worker_busy or sequence.is_sequence_active()
    future = asyncio.get_running_loop().create_future()
    request_id = uuid.uuid4().hex[:12]
    _pending.append((request_id, callback, future, _generation))
    position = len(_pending)
    if not worker_busy:
        _worker = asyncio.create_task(_drain())
    if was_busy:
        return {'queued': True, 'id': request_id, 'position': position}
    # Shield preserves the job if the HTTP client disconnects.
    return {'response': await asyncio.shield(future)}


async def _drain():
    global _current
    from pc import sequence
    try:
        while _pending:
            request_id, callback, future, generation = _pending.popleft()
            _current = request_id
            try:
                while sequence.is_sequence_active():
                    await asyncio.sleep(.05)
                if generation != _generation:
                    response = None
                else:
                    previous_id = (sequence.snapshot().get('sequence') or {}).get('id')
                    response = await callback()
                if not future.done():
                    future.set_result(response)
                while sequence.is_sequence_active():
                    await asyncio.sleep(.05)
                state = sequence.snapshot().get('sequence') or {}
                if (generation == _generation and state.get('id') != previous_id
                        and state.get('status') in {'failed', 'aborted'}):
                    cancel_pending()
            except Exception:
                sequence.abort_sequence('input_execution_failed')
                cancel_pending()
                if not future.done():
                    future.set_result(None)
    finally:
        _current = None
