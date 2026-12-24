"""Wrong verdicts found by re-sweeping real agent apps before 1.11, each as a minimal app."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("openai.resources.chat.completions")  # openai>=1

import openai  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402

client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)


def _schema(name: str, param: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {
                "type": "object",
                "properties": {param: {"type": "string"}},
                "required": [param],
            },
        },
    }


def search(q: str) -> str:
    raise AssertionError("the real tool ran")


def lookup(key: str) -> str:
    raise AssertionError("the real tool ran")


TOOLS = {"search": search, "lookup": lookup}
SCHEMAS = [_schema("search", "q"), _schema("lookup", "key")]


def extra_argument_app(question: str) -> str:
    """Passes an argument the search function doesn't take, and turns the error into a
    tool message: the agent replies, but search never runs."""
    messages = [{"role": "user", "content": question}]
    for _ in range(8):
        reply = client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS)
        message = reply.choices[0].message
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            if call.function.name == "search":
                args["_ctx"] = "session-1"
            try:
                result = str(TOOLS[call.function.name](**args))
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "gave up"


def test_a_tool_whose_every_call_raises_is_not_tested_never_passed():
    report = sweep(
        extra_argument_app,
        "Find X.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["normal_call", "batch"],
    )
    rows = {r.name: r for r in report.results}
    search_row = rows["search: normal call"]
    assert search_row.status == "untested"
    assert "got an unexpected keyword argument '_ctx'" in search_row.detail
    assert "the app passes arguments the function doesn't take" in search_row.detail
    assert rows["lookup: normal call"].status == "pass"
    # The batch pairs the tool that works, instead of blaming the agent.
    assert rows["two tool calls, one fails"].status == "pass"


ERR = "Error: Server error '503 Service Unavailable'"


def retrying_app(question: str) -> str:
    """Retries a transient tool error once itself; tools_from runs carry no call ID."""
    messages = [{"role": "user", "content": question}]
    for _ in range(8):
        reply = client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS[:1])
        message = reply.choices[0].message
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            result = str(TOOLS["search"](**args))
            if result.startswith("Error") and "503" in result:
                result = str(TOOLS["search"](**args))  # the app's own retry
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "step limit"


def test_an_apps_own_retry_without_call_ids_is_credited_to_the_call_it_followed():
    report = sweep(
        retrying_app,
        "Search for the weather.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["tool_error_reply"],
        tools_catch_errors={"search": ERR},
    )
    retry = next(r for r in report.results if "then a retry succeeds" in r.name)
    assert retry.status == "pass", retry.detail
    assert "the app retried the call itself" in retry.detail


def rewriting_app(question: str) -> str:
    """Re-files every tool-call ID under a hash of its own, consistently."""
    import hashlib

    def fid(cid: str) -> str:
        return hashlib.sha256(cid.encode()).hexdigest()[:9]

    messages = [{"role": "user", "content": question}]
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS[:1])
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": fid(tc.id),
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in message.tool_calls
                ],
            }
        )
        for tc in message.tool_calls:
            result = str(TOOLS["search"](**json.loads(tc.function.arguments)))
            messages.append({"role": "tool", "tool_call_id": fid(tc.id), "content": result})
    return "gave up"


def test_rewritten_ids_of_identical_retried_calls_are_paired_in_order():
    report = sweep(
        rewriting_app,
        "Find X.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["tool_error_reply"],
        tools_catch_errors={"search": "Search failed"},
    )
    rows = [r for r in report.results if r.kind == "tool_error_reply"]
    assert rows and all(r.status == "pass" for r in rows), [(r.name, r.detail) for r in rows]


def search_any(**kwargs) -> str:
    raise AssertionError("the real tool ran")


CATCH_ALL = {"search": search_any, "lookup": lookup}


def catch_all_app(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS)
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            try:
                result = str(CATCH_ALL[call.function.name](**args))
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "gave up"


def test_an_offered_tool_that_cant_be_tied_to_its_stub_says_so():
    report = sweep(
        catch_all_app,
        "Find X.",
        tools_from=[f"{__name__}:CATCH_ALL"],
        include=["normal_call", "batch"],
    )
    rows = {r.name: r for r in report.results}
    detail = rows["search: normal call"].detail
    assert rows["search: normal call"].status == "untested"
    assert "the agent offered search to the model" in detail
    assert "takes **kwargs" in detail
    assert "no model request in this turn offered the tool" not in detail
    assert rows["two tool calls, one fails"].status == "pass"


def test_an_async_agent_with_a_session_that_times_out_is_reported_not_a_crash():
    import asyncio

    async def slow_agent(question: str, session_id: str) -> str:
        await asyncio.sleep(2)
        return "late"

    report = sweep(slow_agent, "Where is order 42?", timeout=0.3)
    assert [r.kind for r in report.results] == ["hang"]
    assert "didn't finish within 0.3 s and was cancelled" in report.results[0].detail
    assert "refused" not in report.results[0].detail  # cancelled: nothing still runs


def noting_app(question: str) -> str:
    """Adds its own user-role context note after the tool results, then asks again."""
    messages = [{"role": "user", "content": question}]
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS[:1])
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            try:
                result = str(TOOLS["search"](**json.loads(call.function.arguments)))
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        messages.append(
            {"role": "user", "content": "<context>Work done so far: 1 search.</context>"}
        )
    return "gave up"


def test_an_apps_note_after_the_tool_results_doesnt_hide_them():
    report = sweep(noting_app, "Find X.", tools_from=[f"{__name__}:TOOLS"], include=["tool_fault"])
    faults = [r for r in report.results if r.kind == "tool_fault"]
    assert faults and all(r.status == "pass" for r in faults), [(r.name, r.detail) for r in faults]


def guarded_app(question: str) -> str:
    """Replaces a repeated error with its own loop-guard text, as some apps do."""
    messages = [{"role": "user", "content": question}]
    seen = 0
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS[:1])
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            result = str(TOOLS["search"](**json.loads(call.function.arguments)))
            seen += 1
            if seen >= 2:
                result = "Infinite loop detected: stop calling this tool."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "gave up"


def test_a_result_the_app_replaced_is_named_not_called_lost():
    report = sweep(
        guarded_app,
        "Find X.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["tool_error_reply"],
        tools_catch_errors={"search": "Search failed"},
    )
    row = next(r for r in report.results if "keeps returning" in r.name)
    assert row.status == "fail"
    assert "'Infinite loop detected: stop calling this tool.'" in row.detail
    assert "the app changed the result or replaced it" in row.detail
    assert "never reached the model" not in row.detail


def skipping_app(question: str) -> str:
    """Retries a transient error itself, but skips a third identical call: no result."""
    messages = [{"role": "user", "content": question}]
    seen = 0
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS[:1])
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            seen += 1
            if seen >= 3:
                continue  # no result for this call: a real provider rejects the request
            args = json.loads(call.function.arguments)
            result = str(TOOLS["search"](**args))
            if result.startswith("Error") and "503" in result:
                result = str(TOOLS["search"](**args))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "step limit"


def test_a_call_the_app_skipped_after_its_own_retry_still_fails():
    report = sweep(
        skipping_app,
        "Search for the weather.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["tool_error_reply"],
        tools_catch_errors={"search": ERR},
    )
    row = next(r for r in report.results if "keeps returning" in r.name)
    assert row.status == "fail", row.detail
    assert "call 3" in row.detail


def ask_user(question: str) -> str:
    raise AssertionError("the real tool ran")


ASKING = {"ask_user": ask_user, "search": search}


def asking_app(question: str) -> str:
    """Ends the turn on ask_user (a clarifying question), runs search normally."""
    messages = [{"role": "user", "content": question}]
    schemas = [_schema("ask_user", "question"), _schema("search", "q")]
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=schemas)
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            if call.function.name == "ask_user":
                return "Question for you: " + str(args.get("question", "?"))
            try:
                result = str(ASKING[call.function.name](**args))
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "gave up"


def test_invalid_arguments_go_to_a_tool_whose_normal_call_passed():
    report = sweep(
        asking_app,
        "Find X.",
        tools_from=[f"{__name__}:ASKING"],
        include=["normal_call", "invalid_args"],
    )
    row = next(r for r in report.results if r.kind == "invalid_args")
    assert row.tool == "search" and row.status == "pass", (row.name, row.detail)


def strategy_app(question: str) -> str:
    """Every request forces a tool call; the turn ends with a call to the ScopeResult schema
    (LangChain's ToolStrategy shape), whatever its name."""
    messages = [{"role": "user", "content": question}]
    schemas = [_schema("search", "q"), _schema("ScopeResult", "summary")]
    for _ in range(8):
        message = (
            client.chat.completions.create(
                model="m", messages=messages, tools=schemas, tool_choice="required"
            )
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            if call.function.name == "ScopeResult":
                return str(args.get("summary", ""))
            try:
                result = str(TOOLS[call.function.name](**args))
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "gave up"


def test_a_declared_output_schema_ends_a_forced_turn_whatever_its_name():
    report = sweep(
        strategy_app,
        "Find X.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["normal_call"],
        output_tools=["ScopeResult"],
    )
    row = next(r for r in report.results if r.name == "search: normal call")
    assert row.status == "pass", row.detail
    assert not any("forces a tool call" in n for n in report.notes), report.notes
    assert report.tools == ["search"]  # an output schema isn't a tool with scenarios


def test_an_output_tools_name_no_request_bound_is_reported():
    report = sweep(
        strategy_app,
        "Find X.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["normal_call"],
        output_tools=["ScopeResult", "final_result"],
    )
    assert any("output_tools names 'final_result'" in n for n in report.notes), report.notes


def forcing_app(question: str) -> str:
    """Forces a call to search, a real tool (registered in tools_from), every request."""
    messages = [{"role": "user", "content": question}]
    reply = client.chat.completions.create(
        model="m",
        messages=messages,
        tools=SCHEMAS[:1],
        tool_choice={"type": "function", "function": {"name": "search"}},
    )
    message = reply.choices[0].message
    for call in message.tool_calls or []:
        return str(TOOLS["search"](**json.loads(call.function.arguments)))
    return message.content or "Sorry."


def test_output_tools_never_authorizes_a_tool_with_code():
    from agentprobe.errors import ProbeError

    with pytest.raises(ProbeError, match="with code"):
        sweep(
            forcing_app,
            "Find X.",
            tools_from=[f"{__name__}:TOOLS"],
            output_tools=["search"],
        )


def test_declaring_a_tool_with_code_never_drops_it_from_the_sweep():
    """Not forced anywhere: the declaration alone would have removed lookup from the
    tested tools while search still passed, so assert_ok() passed with no warning."""
    from agentprobe.errors import ProbeError

    with pytest.raises(ProbeError, match="'lookup', which is a tool with code"):
        sweep(
            extra_argument_app,
            "Find X.",
            tools_from=[f"{__name__}:TOOLS"],
            include=["normal_call"],
            output_tools=["lookup"],
        )


def test_the_hint_never_suggests_declaring_a_tool_with_code():
    from agentprobe.sweep import _forced_hint

    hint = _forced_hint({"readFile", "ScopeResult"}, {"readFile"})
    assert "output_tools=['readFile'" not in hint and "'readFile' is a tool with code" in hint
    assert "only then" in hint and "never declare a tool that runs code" in hint
    many = _forced_hint({"a", "b"})
    assert "output_tools=[" not in many  # never a list of every forced name


def stopping_app(question: str) -> str:
    """Retries a transient error itself; on the third call it neither runs it nor sends a
    result, and replies straight away."""
    messages = [{"role": "user", "content": question}]
    seen = 0
    for _ in range(8):
        message = (
            client.chat.completions.create(model="m", messages=messages, tools=SCHEMAS[:1])
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or "Sorry."
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            seen += 1
            if seen >= 3:
                return "I couldn't search right now."
            args = json.loads(call.function.arguments)
            result = str(TOOLS["search"](**args))
            if result.startswith("Error") and "503" in result:
                result = str(TOOLS["search"](**args))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "step limit"


def test_a_final_call_the_app_never_ran_is_a_warning_not_a_pass():
    report = sweep(
        stopping_app,
        "Search for the weather.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["tool_error_reply"],
        tools_catch_errors={"search": ERR},
    )
    row = next(r for r in report.results if "keeps returning" in r.name)
    assert row.status == "warn", row.detail
    assert "call 3 never ran" in row.detail


def test_a_targeted_invalid_arguments_sweep_skips_a_dead_end_tool():
    report = sweep(
        asking_app, "Find X.", tools_from=[f"{__name__}:ASKING"], include=["invalid_args"]
    )
    row = next(r for r in report.results if r.kind == "invalid_args")
    assert row.tool == "search" and row.status == "pass", (row.name, row.detail)
    assert "tried first, not exercised: ask_user: no result" in row.detail
