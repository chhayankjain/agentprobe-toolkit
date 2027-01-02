---
description: Script the model's responses to test what your agent does when the model sends bad tool arguments, calls an unknown tool, loops, or replies with nothing. Includes a model-call budget.
---

# Script the model

Tool faults are half of what breaks agents. The other half starts with the **model**:

- it sends arguments that fail the tool's schema;
- it calls a tool that doesn't exist;
- it keeps calling tools, or never calls one, so the loop never ends;
- it replies with empty text.

A scripted model lets you write a test for each of these. You list the responses, AgentProbe Toolkit serves them in order, and the probe's gate checks that the script was actually used. *Since 1.6.*

!!! note "What a script tests"
    A script tests your agent's **control flow**: *if* the model responds this way, does the agent handle it? It says nothing about model intelligence, or about whether a given model *will* respond this way. For that you still need runs with a real model.

## Bad tool arguments reach the model

The agent below runs tools in a loop. When the model sends a bad tool call, the agent passes the error back so the model can correct itself. The test fails if the error ends the run instead.

```python
from langchain_core.messages import HumanMessage, ToolMessage

from agentprobe.testing import probe, script


def order_status(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id}: shipped"


def my_agent(llm, question):
    bound = llm.bind_tools([order_status])
    messages = [HumanMessage(question)]
    for _ in range(5):
        ai = bound.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            try:
                result = order_status(**call["args"])
            except TypeError as exc:  # bad arguments: tell the model
                result = f"error: {exc}"
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return "I could not finish."


def test_bad_arguments_reach_the_model():
    with probe() as p:
        model = p.model(
            script.tool_call("order_status", {"order": "42"}),  # wrong argument name
            script.tool_call("order_status", {"order_id": "42"}),
            script.reply("Order 42 has shipped."),
            max_calls=5,
        )
        result = p.run(lambda q: my_agent(model.langchain(), q), "Where is order 42?")

        result.assert_no_crash()
        result.assert_model_received("unexpected keyword", role="tool")
        result.assert_every_tool_call_answered()
        result.assert_answer_contains("shipped")
```

If the agent let the `TypeError` escape, the run would end after the first model call:
- `assert_no_crash` would fail;
- `assert_every_tool_call_answered` would be **unassessed**, because no later request reached the model;
- the gate would report steps 2 and 3 as unused.

## A loop that never ends fails the test

`script.repeat(step)` serves the same response on every call. Pair it with `max_calls` so a runaway loop fails the test quickly instead of running thousands of model calls:

```python
def test_a_model_that_never_stops_calling_tools_is_bounded():
    with probe() as p:
        model = p.model(
            script.repeat(script.tool_call("order_status", {"order_id": "42"})),
            max_calls=20,
        )
        result = p.run(lambda q: my_agent(model.langchain(), q), "Where is order 42?")

        result.assert_no_crash()  # my_agent stops itself after 5 turns
        result.assert_model_calls_at_most(5)
```

Request 21 would be rejected with `ModelBudgetExceeded` and fail the gate, *even if the agent caught the exception*.

## Agents that don't use LangChain

`model.serve()` starts a local endpoint that speaks the OpenAI Chat Completions API. Point any client that accepts a `base_url` at it:

```py
import openai

with probe() as p:
    model = p.model(
        script.tool_call("order_status", raw_args='{"order_id": '),  # malformed JSON
        script.reply("Sorry, I could not check that order."),
    )
    with model.serve() as server:
        client = openai.OpenAI(base_url=server.base_url, api_key=server.api_key)
        result = p.run(lambda q: my_openai_agent(client, q), "Where is order 42?")
    result.assert_no_crash()
    result.assert_every_tool_call_answered()
```

The same works for frameworks built on the OpenAI client (pydantic-ai's `OpenAIChatModel`, for example). The endpoint itself needs only the standard library:

```python
import json
import urllib.request


def ask(base_url, question):
    body = {"model": "any", "messages": [{"role": "user", "content": question}]}
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def test_the_server_needs_no_client_library():
    with probe() as p:
        model = p.model(script.reply("hello"))
        with model.serve() as server:
            result = p.run(lambda q: ask(server.base_url, q), "hi")
        result.assert_answer_contains("hello")
```

The server supports **one** request: `POST {base_url}/chat/completions`, without streaming. A streaming request, another endpoint (such as the Responses API) or `n > 1` gets HTTP 400 and fails the gate. It never gets a made-up answer.

## Steps

| Step | Behavior |
|---|---|
| `script.tool_call(name, args=None, *, raw_args=None, id=None, text="")` | One tool call. `args` is a dict, or a function that computes it from what the model has received (see below). `raw_args` is a string delivered unchanged, such as malformed JSON. By default every delivery gets a fresh, unique ID. `text` is sent in the same response, as a model narrates a call ("Let me check that order…"); *since 1.12*. |
| `script.tool_calls(*calls, text="")` | Several tool calls in one response, with the response's `text` |
| `script.reply(text)` | A final text answer. `reply("")` is the empty reply. |
| `script.rate_limited(provider=..., retry_after=...)` | A provider-shaped HTTP 429 exception, built by the installed SDK from a response with the provider's JSON error body and a `retry-after` header. |
| `script.timed_out(provider=...)` | A provider-shaped timeout exception raised immediately. |
| `script.repeat(step, times=None)` | The step `times` times, or on every later call. An unbounded `repeat` must come last and needs `max_calls`. |

### A model that narrates, then goes quiet

Models often write a line next to a tool call, and the turn after the tool result can come
back empty. An app that keeps the last text it saw then shows the narration as the answer:

```py
m = p.model(
    script.tool_call("order_status", {"order_id": "42"}, text="Let me check that order."),
    script.reply(""),
)
r = p.run(lambda q: my_app.answer(q, llm=m.langchain()), "Where is order 42?")
assert r.answer != "Let me check that order."
```

### Pass a value your app creates during the run

*Since 1.10.* Many agents pass a value from one tool to the next that only exists once the run starts: an order ID, an approval ID, a reservation, an uploaded file. Give `args` a function, and the arguments are computed when the step is served, from what the model has received so far:

```python
import json
import uuid

from langchain_core.messages import HumanMessage, ToolMessage

from agentprobe.testing import probe, script

PLACED = []


def propose(item: str) -> str:
    """Propose an order. The app creates the approval ID."""
    return json.dumps({"approval_id": f"appr-{uuid.uuid4().hex[:8]}"})


def place(approval_id: str) -> str:
    """Place an approved order."""
    PLACED.append(approval_id)
    return f"placed {approval_id}"


def order_agent(llm, question):
    tools = {"propose": propose, "place": place}
    bound = llm.bind_tools(list(tools.values()))
    messages = [HumanMessage(question)]
    for _ in range(5):
        ai = bound.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            result = tools[call["name"]](**call["args"])
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return "I could not finish."


def test_the_order_is_placed_with_the_id_the_app_created():
    with probe() as p:
        model = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call(
                "place", lambda seen: {"approval_id": seen.tool_json("propose")["approval_id"]}
            ),
            script.reply("Ordered."),
        )
        order_agent(model.langchain(), "Order a lamp")

    assert PLACED and PLACED[-1].startswith("appr-")
```

`seen` holds the request the model is answering:

| | |
|---|---|
| `seen.tool_result(name)` | The latest result for a call to `name`, as text |
| `seen.tool_json(name)` | The same result, parsed as JSON |
| `seen.tool_results(name)` | Every result for `name`, oldest first |
| `seen.messages` | The request's messages (a copy) |

Results are matched to their call by its tool-call ID, so this works over HTTP too, where tool messages carry no name.

It never sends a guess. If the function raises (the result isn't there yet, isn't JSON, lacks the key) or returns something other than a dict that is valid JSON (NaN and Infinity aren't), nothing is sent: the request is recorded as `args_failed`, your agent gets `ComputedArgumentsFailed`, and the gate fails even if the agent catches it. The arguments actually sent are recorded with the request (`m.calls[i].returned_tool_calls`), so the report shows what the model did. The function runs outside the scripted model's lock, so it can read the model (`m.calls`) and a slow one can't hold up the run's deadline; a second request to the same model while it runs is still rejected as an overlap. Any error it raises, including a `BaseException`, is recorded as `args_failed` before it reaches your agent. The arguments recorded are exactly the JSON sent: non-string keys become strings and tuples become lists.

## Inject provider failures offline

*Since 1.8 ([#106](https://github.com/chhayankjain/agentprobe-toolkit/issues/106)).*

Provider-fault steps are supported by `model.langchain()` and use the selected
SDK's real exception class. Install the relevant optional extra (`[openai]` or
`[anthropic]`) in addition to `[langchain]`:

```py
import openai

with probe() as p:
    model = p.model(
        script.rate_limited(provider="openai", retry_after=25),
        script.reply("Done."),
    )
    llm = model.langchain().with_retry(
        retry_if_exception_type=(openai.RateLimitError,),
        wait_exponential_jitter=False,
        stop_after_attempt=2,
    )
    answer = llm.invoke("Do the task")

assert answer.content == "Done."
assert [call.outcome for call in model.calls] == ["injected", "served"]
assert model.calls[0].retry_after == 25
```

The exception is raised above the provider SDK, so this tests the agent or
LangChain retry policy; it does not test the SDK's own transport retries. Each
retry crosses the scripted model and is recorded as another attempt. The fault
counts as exercised when injected; check recovery with explicit assertions.
Reports record the fault type and `retry_after`, not the exception text.

This mode is offline: the scripted model never calls a live provider. After the
script runs out, another attempt raises `ScriptExhausted` and fails the gate.
Timeout steps raise immediately; they do not simulate stalled requests, cancel
in-flight work or enforce deadlines. Provider-fault steps are not supported by
`model.serve()`, `with_structured_output()` or batch calls; those
paths raise and fail the gate instead of passing through. Through LangChain,
`stream()` and `astream()` serve each scripted reply as a single chunk and raise
scripted provider faults directly.
With the LangChain front end (`model.langchain()`), non-streamed replies put a `raw_args` string that isn't a JSON object in `AIMessage.invalid_tool_calls`, the same way LangChain's provider integrations report unparsable arguments. Streamed replies (including `invoke()` when LangChain streams internally, such as under LangGraph `stream_mode="messages"` or with a streaming callback) parse partial JSON in chunks, so malformed `raw_args` such as `'{"order_id": '` may instead yield a valid tool call with `args={}` and an empty `invalid_tool_calls`. In both cases, the raw string is kept in `additional_kwargs["tool_calls"]` (and on streamed replies, in `tool_call_chunks[].args`). With the server it is the `arguments` string, byte for byte.

## What fails the gate

The test fails, at the end of the `with` block, if:

| Rule | Exception raised inside the agent |
|---|---|
| A step was never used, or a `repeat(times=n)` was delivered fewer than n times. Turn this off with `allow_unused=True`. | none |
| The agent asked for a response after the last step | `ScriptExhausted` |
| The agent asked for more than `max_calls` responses | `ModelBudgetExceeded` |
| A step's computed arguments couldn't be built: the function raised or didn't return a dict that is valid JSON. Nothing is sent. *Since 1.10.* | `ComputedArgumentsFailed` |
| A request arrived while another response was still being built. This catches a request that overlaps a slow response; it does **not** detect every concurrent call (see Limits). | `ScriptOverlap` |
| A request the front end doesn't support: `stream: true` over HTTP, a request with no messages, an invalid Chat Completions body, another endpoint or HTTP method | `UnsupportedModelRequest` (HTTP 400, or 501 for methods the server can't dispatch) |

An invalid request is rejected before a step is chosen, so a broken client integration can't use up the script and look like it works. Every request the server receives is recorded, including malformed HTTP, a bad `Content-Length`, a body over 10 MB, a client that stalls for 10 seconds anywhere in a request (request line, headers or body), and any unexpected error while handling it. An idle connection that sends nothing is not a request and is not recorded. The server checks for a `model`, a non-empty `messages` list with known roles, a `tool_call_id` on tool messages, complete assistant tool calls, and function tools with names.

Tool-call IDs are unique within a script. Two steps can't use the same explicit `id`, and explicit IDs can't start with `agentprobe_call_`, the prefix used for generated ones. Otherwise an answer to one call could be mistaken for an answer to another.

Each exception is recorded **before** it is raised, so the gate fails even if your agent catches it. All of them subclass `ModelCallRejected`, an `AgentProbeError`. They are harness failures, not simulated provider errors.

The budget is checked, and the response chosen, under one lock before anything is returned. At most `max_calls` requests are ever served. Every attempt counts, including retries: the server rejects with HTTP 400, which the OpenAI SDK doesn't retry, and a client that retries anyway is rejected each time.

Requests that arrive after the probe has closed (for example from an agent still running past its `timeout`) are rejected with `ModelCallAfterProbe` and recorded as late. They are never evidence, and they don't fail the gate. The server stops when the probe closes, even if your test forgot the `with` block. After that, requests fail with "connection refused".

## Assertions

| Assertion | Passes when | Unassessed when |
|---|---|---|
| `assert_model_calls_at_most(n)` | At most *n* requests reached the scripted model, rejected ones included | The agent is still running |
| `assert_model_received(pattern, *, role=None, request=None, model=None, before_call=None, args=None, call_id=None, occurrence=None)` | A message sent to the model matches *pattern* (a case-insensitive substring or a compiled regex). `role` is `"user"`, `"assistant"`, `"tool"` or `"system"`. | With no request or call selected, the run ended right after a tool call. With a request or call selected, observation was interrupted before that request or call |
| `assert_every_tool_call_answered()` | Every tool call the model returned came back as a `tool` message with the same ID in a later request, including several calls in one response | A call had no later request, or no tool calls were returned |

**Unassessed is not passed**, and it fails a required assertion. Without `request=`, later requests that lack the expected message are evidence of absence. `assert_every_tool_call_answered` checks that tool calls were completed. It says nothing about whether the task was done correctly.

`result.model_calls` holds the requests since the previous result in the probe, as copies: editing them never changes the recorded evidence. Each record includes the outcome, the step served, the messages received (role, content, name, tool-call IDs), the tools offered and the tool calls returned. The records are also in `result.to_dict()`. Like `raw_args`, the messages in `result.model_calls` are the evidence as received, not redacted; `summary()` and `to_dict()` redact them.

### Check one request

A review sent a turn late can still pass `result.assert_model_received("review")`. To check that it arrived on time:

```py
result.assert_model_received("review", role="user", request=2)
result.assert_model_received("review", role="user", request=2, model=reviewer)
```

For requests from A, B, A, the first check inspects B's request. If `reviewer` is A, the second inspects A's second request. Pass the object returned by `p.model(...)` or its 1-based `model` number from the report.

`run_index` counts starts from 1 in each run, including rejections and injected faults. Late requests don't count. The report still groups requests by model, and `index` still counts across runs for that model.

A missing message in an observed request fails. If the run finishes before request N, the failure reports how many requests were seen. If cancellation or a deadline cut observation short, a request that wasn't seen is unassessed.

### Check the input and result of a particular call

If the number of turns varies, check the request that prompted the model to call a tool. For example, did it see the review when it chose to place the order? Did it get the right result for its second lookup?

```py
result.assert_model_received("review", role="user", before_call="place")
result.assert_tool_result_delivered("lookup", args={"order": 1}, occurrence=2, contains="DENIED")
```

For repeated calls, both checks accept `occurrence=`. Count matching calls from 1 in request start order. Two calls in the same reply count separately in the order the model returned them. Both saw the same input, but each has its own result ID. Use distinct IDs across models. If another model returned the same call ID in this run before the issuing model’s next request, delivery is unassessed, even if the arguments differ. A call that came back only after that request doesn't count, even if its request started earlier, unless your code read it through the model's `calls` first: reading `calls` makes every call recorded so far count as seen. Keep IDs distinct across runs if you reuse message history.

## Limits

- Scripts are sequential. Responses are not matched to requests (replaying recorded responses is planned in [#105](https://github.com/chhayankjain/agentprobe-toolkit/issues/105)).
- Concurrent model calls (for example, parallel LangGraph branches) are served in the order they arrive, each getting the next step, so which caller gets which step isn't defined. `ScriptOverlap` only catches a request that arrives while another response is being built. Give each concurrent caller its own scripted model, or keep model calls sequential, when the order matters.
- `tool_choice` (from `bind_tools(..., tool_choice=...)` or in a request body) is accepted and ignored: the script decides whether the model calls a tool.
- The LangChain model never uses LangChain's cache (`cache=False`), so a global `set_llm_cache` can't answer requests instead of the script.
- No streaming over HTTP (`model.serve()` rejects `stream: true`). Through LangChain, `stream()` and `astream()` (and LangGraph `stream_mode="messages"`) serve each scripted reply as one chunk.
- Only one API surface for the server.
- One scripted model serves whoever calls it. If your agent uses the same model object for several roles, such as an agent, a checker and a summarizer, all of their calls consume steps in arrival order.
- Provider faults (rate limits and timeouts) work only through `model.langchain()`, and are raised above the provider SDK: they test your agent's or LangChain's retry policy, not the SDK's own transport retries. Timeouts raise immediately; they don't simulate a stalled request. See [Inject provider failures offline](#inject-provider-failures-offline).
