# Sweep an agent for failures (experimental)

**Its tests pass. The sweep finds 12 failing scenarios.**

`support_bot.py` is a small LangGraph bot built the usual way: a real `ChatOpenAI` model and
real tools, created at import time. Its ordinary pytest tests (`test_support_bot.py`) pass on
LangGraph's default setup: the bot answers from the real order lookup and handles small talk.
One AgentProbe Toolkit sweep of the same bot finds 12 failing scenarios across four problems:

- a tool failure ends the request;
- an empty model reply reaches the user as an empty message, also right after a tool result;
- a model that keeps calling tools runs past 60 model calls;
- a tool call cut off at the token limit stays in the conversation without a result, so OpenAI
  refuses the user's next message.

No API key and no live requests: the model is intercepted and the tools are stubbed.
`test_sweep_support_bot.py` is one call per test, with no scenarios to write.

```bash
pip install "agentprobe-toolkit[langchain]>=1.11.0" langchain-openai pytest
pytest examples/sweep -v -s
```

The sweep passes the hardened bot. LangGraph's default setup (`ToolNode` re-raises tool errors,
the default step limit) is caught:

```text
AgentProbe sweep: 19 scenarios (7 passed, 12 failed). Tools: lookup_order, refund_order
Tool faults ran on both tools.

4 problems found:

1. If a tool raises, the request ends (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). The sweep raised these errors in place of the tools, so their own code didn't run: a tool that already catches its errors and returns a message can't end the request this way.

2. The user gets an empty reply (4 scenarios)
   e.g. model returns an empty reply: the request ended without an error, but the user got no visible reply
   Usual fix: make every path end with a visible reply: the model's answer, or your own message when a limit or an error stops the run. A streaming route must send that message too, even when no tokens were streamed.

3. A model that keeps calling tools isn't stopped cleanly (1 scenario)
   e.g. model keeps calling tools: not stopped: still calling tools after 60 model calls (the sweep's limit; raise loop_cap= if the agent has a higher one)
   Usual fix: set a step limit (LangGraph: recursion_limit) and return a clear reply when it's reached, instead of an error.

4. The app sends the model a tool call without its result, or a result without its call (1 scenario)
   e.g. model's tool call is cut off at the token limit: the request ended without an error, but the user got no visible reply; with the next question, the app sent the model a call to lookup_order without its result, which OpenAI and Anthropic refuse (HTTP 400)
   Usual fix: add a result for every tool call, also when the tool fails or never ran (an error message will do), and keep each call with its result when you save or trim the conversation.

Passed: plain reply, normal tool calls (2), empty tool results (2), unknown tool name, invalid arguments.

Per-scenario table: print(report.table())
```

See the guide: [Sweep an agent for failures](../../docs/guides/sweep.md).
