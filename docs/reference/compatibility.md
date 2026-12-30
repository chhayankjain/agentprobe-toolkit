---
description: What AgentProbe Toolkit supports today, per execution path - tool wrapping, the LangChain scripted model and the OpenAI-compatible scripted server - and what is not supported yet.
---

# Compatibility

AgentProbe Toolkit has three ways in: wrapping your tools, scripting the model through
LangChain, and scripting the model over HTTP. What works depends on the path,
not only on the framework. Unsupported operations sent through the scripted model
are rejected and recorded. Calls outside AgentProbe Toolkit's wrapped tools or scripted
endpoint are not automatically intercepted. Required scenarios that remain
unexercised fail the gate.

## Framework versions

The `[langchain]` extra supports langchain-core 1.4.6, langchain 1.3.9 and langgraph 1.2.4 or
later. langchain 1.3.9 is the first release with the fix for CVE-2026-55443, and it needs
langchain-core 1.4.6 and langgraph 1.2.4. *(Raised in 1.9.2, from langchain-core 1.4.0,
langchain 1.2.11 and langgraph 1.2.0, past the advisories identified for them; a dependency audit
of the environment at these minimums found no known vulnerabilities.)* Every night, CI runs the test suite and the examples (all but the tests marked
`slow` or `integration`) in three configurations:

- the **newest** LangChain, LangGraph, OpenAI, Anthropic and pydantic-ai releases, on Python 3.11
  and on Python 3.15 (the OpenAI, Anthropic and pydantic-ai client tests must run, not skip);
- the **oldest** supported framework versions, exactly as pinned in
  `.github/compat/minimum.txt`, on Python 3.11 (without the provider SDKs, whose tests skip).

AgentProbe Toolkit hooks into LangChain's chat-model and tool internals, so this is where a framework
release that changes them is caught first. Each run's summary lists the versions it tested, and a
failure opens an issue titled "Nightly compatibility check failed". *Since 1.9.*

## Tools: `p.wrap()`

| Your tools | Supported | Notes |
|---|---|---|
| Plain functions, sync or async | Yes | |
| Objects with `async def __call__` | Yes | |
| Bound methods, such as a tool object's `execute` | Yes | Pass them in a dict, `p.wrap({"query_order": tool.execute})`; the key is the tool's name in rules and assertions |
| LangChain `BaseTool`, `StructuredTool`, `Tool` | Yes | `_run` and `_arun` are wrapped. Calls to `func` and `coroutine` directly are intercepted too, *since 1.8* (#153). Each call is recorded once |
| A list, tuple or `{name: tool}` dict of the above | Yes | Same container type back. Each name must belong to one tool per probe: two different tools with the same name (from one factory, or lambdas) raise `ProbeError`, *since 1.8* (#177). Name functions with a dict; a LangChain tool keeps its own name even under a dict key, so rename a copy first: `tool.model_copy(update={"name": ...})` |
| Tools the agent imports at module level | Not directly | The agent has to receive its tools, or the test swaps them in itself. See the [case study](../case-studies/agents-from-scratch.md) |
| An already-compiled LangGraph graph | Not yet | Build the graph from the wrapped tools ([#64](https://github.com/chhayankjain/agentprobe-toolkit/issues/64)) |
| MCP tools through `langchain-mcp-adapters` | Yes | They are LangChain tools. [The sweep](../guides/sweep.md#agents-with-mcp-tools) fails them the way a real server does, *since 1.12* |
| MCP tools through another client | Not yet | An MCP fault proxy is planned for a later release, on demand ([#80](https://github.com/chhayankjain/agentprobe-toolkit/issues/80)) |
| HTTP calls inside a tool | Indirectly | AgentProbe Toolkit fails or replaces the whole tool call, not individual requests |

## Running the agent: `p.run()` / `p.arun()`

| Agent | Supported |
|---|---|
| A function or async function | Yes |
| A LangChain runnable or compiled LangGraph graph (`invoke` / `ainvoke`) | Yes; tested with `create_react_agent` and `ToolNode` |

## Scripted model: LangChain front end, `model.langchain()`

| Feature | Supported |
|---|---|
| `invoke` / `ainvoke`, tool calling with `bind_tools` | Yes |
| Bad arguments, unknown tools, loops, empty replies, call budgets | Yes |
| Provider faults: `script.rate_limited()`, `script.timed_out()` with OpenAI or Anthropic exception classes | Yes, *since 1.8* |
| Streaming (`stream`, `astream`, LangGraph `stream_mode="messages"`) | No; raises `UnsupportedModelRequest` |
| `with_structured_output()`, batch calls with provider faults | No; raises |

## Scripted model: OpenAI-compatible server, `model.serve()`

For agents that call an OpenAI-compatible endpoint directly: point the client's
`base_url` at the server.

| Feature | Supported |
|---|---|
| `POST /chat/completions`, non-streaming | Yes |
| Tested clients | OpenAI Python SDK (`openai>=1`), Pydantic AI's OpenAI Chat Completions model |
| Bad arguments, unknown tools, loops, empty replies, call budgets | Yes |
| Streaming (`stream: true`), `n > 1` | No; HTTP 400, fails the gate |
| Responses API (`/v1/responses`), Anthropic Messages API (`/v1/messages`), other endpoints | No; fails the gate. `sweep()` and `p.intercept()` serve both through the provider's SDK, *since 1.12* ([guide](../guides/sweep.md#agents-that-call-the-openai-or-anthropic-sdk-directly)) |
| Provider faults | No; use the LangChain front end |
| Concurrent requests | Served in arrival order; give each concurrent caller its own scripted model when the order matters ([details](../guides/scripted-model.md)) |

## Frameworks without a dedicated adapter

AgentProbe Toolkit has no adapter for the OpenAI Agents SDK
([#33](https://github.com/chhayankjain/agentprobe-toolkit/issues/33)), CrewAI
([#32](https://github.com/chhayankjain/agentprobe-toolkit/issues/32)), Google ADK
or LlamaIndex. Tool wrapping still works wherever you can hand the framework
your own functions. The scripted server works with any client that sends
non-streaming Chat Completions requests to a configurable `base_url`.

Using a path that isn't listed here? Open an
[issue](https://github.com/chhayankjain/agentprobe-toolkit/issues) with what
you tried; this page is updated from real integrations.
