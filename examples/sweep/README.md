# Sweep an agent for failures (experimental)

**Its tests pass. The sweep finds 8 failing scenarios.**

`support_bot.py` is a small LangGraph bot built the usual way: a real `ChatOpenAI` model and
real tools, created at import time. Its ordinary pytest tests (`test_support_bot.py`) pass on
LangGraph's default setup: the bot answers from the real order lookup and handles small talk.
One AgentProbe sweep of the same bot finds 8 failing scenarios across two problems:

- a tool failure ends the request;
- a model that keeps calling tools runs past 60 model calls.

No API key and no live requests: the model is intercepted and the tools are stubbed.
`test_sweep_support_bot.py` is one call per test, with no scenarios to write.

```bash
pip install "agentprobe-toolkit[langchain]>=1.9.0" langchain-openai pytest
pytest examples/sweep -v -s
```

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
