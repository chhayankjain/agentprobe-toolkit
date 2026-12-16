# Sweep an agent for failures (experimental)

`support_bot.py` is a small LangGraph bot built the usual way: a real `ChatOpenAI` model
and real tools, created at import time. `test_sweep_support_bot.py` runs AgentProbe's sweep
on it: one call per test, no scenarios and no wiring. The model is intercepted, so no API
key is used and nothing is sent anywhere; tools are stubbed, so their code never runs.

```bash
pip install "agentprobe-toolkit[langchain]>=1.8.0" langchain-openai pytest
pytest examples/sweep -v -s
```

`test_support_bot.py` has ordinary tests for comparison: a fake chat model that replays canned
replies, and no AgentProbe. They pass on LangGraph's default setup, because a happy path never
makes a tool fail or the model loop.

The sweep passes the hardened bot. LangGraph's default setup (`ToolNode` re-raises tool errors,
the default step limit) is caught:

```text
AgentProbe sweep: 16 scenarios (8 passed, 8 failed). Tools: lookup_order, refund_order

2 problems found:

1. A tool failure ends the request (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call).

2. A model that keeps calling tools isn't stopped cleanly (1 scenario)
   e.g. model keeps calling tools: not stopped: still calling tools after 60 model calls
   Usual fix: set a step limit (LangGraph: recursion_limit) and return a clear reply when it's reached, instead of an error.

Passed: plain reply, normal tool calls (2), empty tool results (2), unknown tool name, invalid arguments, empty model reply.

Per-scenario table: print(report.table())
```

See the guide: [Sweep an agent for failures](../../docs/guides/sweep.md).
