---
description: Run a short offline test that catches a streaming keepalive cancelling a tool and verifies the fix.
---

# When a keepalive cancels a tool

A tool needs 35 seconds. The chat stream sends a keepalive every 30 seconds. Does the user get a reply?

If the route uses `asyncio.wait_for()` to wait for the next event, the first timeout cancels the pending read. The tool stops, its result never reaches the model, and the user gets no reply.

## Run both versions

The [example](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/sweep/test_streaming_keepalive.py) uses a 0.2-second keepalive and a 0.6-second tool delay. It runs offline with a dummy key. From the repository root in a fresh Python environment, run

```bash
pip install "agentprobe-toolkit[langchain]>=1.12.0" langchain-openai pytest
python -m pytest examples/sweep/test_streaming_keepalive.py -v -s
```

Both tests should pass. The first verifies that the sweep detects the lost reply. The second verifies that the fixed stream delivers the result. The measured times can vary.

```text
the app stopped the tool after 0.2 s of its 0.6 s (CancelledError); its result never reached the model, and the user got no reply
the tool returned after 0.6 s (measured), and its result reached the model
```

## Keep the read pending

Start one task for the next event. Use `asyncio.wait()` to check whether it finished. If the interval expires, send the keepalive and wait on the same task. The example simulates the timer without an HTTP server.

This runnable example holds the tool result until the first keepalive. The zero-second interval lets you exercise the timeout without waiting for a real clock.

```python
import asyncio
from contextlib import aclosing


async def read_next(events, interval, send_keepalive):
    pending = asyncio.create_task(anext(events))
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if done:
                return pending.result()
            await send_keepalive()
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


def test_keepalive_preserves_result():
    async def run():
        ready = asyncio.Event()

        async def stream():
            await ready.wait()
            yield "Order shipped"

        async def send_keepalive():
            ready.set()

        async with aclosing(stream()) as events:
            reply = await read_next(events, 0, send_keepalive)
            assert reply == "Order shipped"

    asyncio.run(asyncio.wait_for(run(), timeout=2))


test_keepalive_preserves_result()
```

[See the fix and the possible verdicts](sweep.md#a-tool-that-takes-a-while) · [Try the support bot](../getting-started.md#try-the-support-bot)
