import asyncio

from pc import input_queue as queue, sequence


def test_fifo_waits_for_actual_completion_and_has_bounded_capacity(monkeypatch):
    async def scenario():
        monkeypatch.setattr(queue, '_worker', None)
        monkeypatch.setattr(queue, '_current', None)
        monkeypatch.setattr(queue, 'MAX_PENDING', 1)
        queue.cancel_pending()
        active = False
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []
        monkeypatch.setattr(sequence, 'is_sequence_active', lambda: active)
        monkeypatch.setattr(sequence, 'snapshot', lambda: {'sequence': None})
        async def first():
            nonlocal active
            calls.append('first')
            started.set()
            await release.wait()
            active = True
            return 'accepted'
        async def second():
            calls.append('second')
        task = asyncio.create_task(queue.submit(first))
        await started.wait()
        assert (await queue.submit(second))['queued']
        assert (await queue.submit(second))['full']
        release.set()
        assert (await task)['response'] == 'accepted'
        await asyncio.sleep(.06)
        assert calls == ['first']
        active = False
        await asyncio.wait_for(queue._worker, 1)
        assert calls == ['first', 'second']
        assert not queue.busy()
    asyncio.run(scenario())


def test_stop_cancels_reserved_input_waiting_for_previous_motion(monkeypatch):
    async def scenario():
        monkeypatch.setattr(queue, '_worker', None)
        queue.cancel_pending()
        active = True
        calls = []
        monkeypatch.setattr(sequence, 'is_sequence_active', lambda: active)
        monkeypatch.setattr(sequence, 'snapshot', lambda: {'sequence': None})
        async def callback():
            calls.append('must not execute')
        assert (await queue.submit(callback))['queued']
        await asyncio.sleep(.01)
        queue.cancel_pending()
        active = False
        await asyncio.wait_for(queue._worker, 1)
        assert calls == []
    asyncio.run(scenario())
