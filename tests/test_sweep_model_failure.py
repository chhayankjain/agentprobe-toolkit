"""The sweep's model-failure scenario: the provider refuses requests mid-answer."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langchain_openai")
openai = pytest.importorskip("openai")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"real {query}"


def _model(name: str = "gpt-4o", *tools: Any) -> Any:
    return ChatOpenAI(model=name, api_key="sk-test", max_retries=0).bind_tools(list(tools))


def _app(on_error: Any = None, *, models: tuple[str, ...] = ("gpt-4o",), tries: int = 1) -> Any:
    """A tool loop that saves each message. *on_error* makes the reply when the model fails."""
    sessions: dict[str, list[Any]] = {}

    def ask(history: list[Any]) -> Any:
        for i, name in enumerate(models):
            for left in reversed(range(tries)):
                try:
                    return _model(name, lookup).invoke(history)
                except openai.RateLimitError:
                    if not left and i == len(models) - 1:
                        raise

    def chat(question: str, session_id: str) -> Any:
        history = sessions.setdefault(session_id, [])
        history.append(HumanMessage(question))
        while True:
            try:
                reply = ask(history)
            except openai.RateLimitError as exc:
                if on_error is None:
                    raise
                return on_error(exc)
            history.append(reply)
            if not reply.tool_calls:
                return reply.text
            for call in reply.tool_calls:
                history.append(ToolMessage(lookup.invoke(call["args"]), tool_call_id=call["id"]))

    return chat


def _row(agent: Any, **options: Any) -> Any:
    report = sweep(agent, "q", include=["model_failure"], **options)
    (row,) = [r for r in report.results if r.kind == "model_failure"]
    return row


def test_an_exception_is_a_warning_and_the_next_question_is_checked():
    row = _row(_app())
    assert (row.status, row.causes) == ("warn", []), row.detail
    assert row.error.startswith("RateLimitError")
    assert row.name == "the model is rate limited after lookup ran"
    assert (row.model_calls, row.tool_calls) == (2, 1)


def test_the_apps_own_message_passes():
    row = _row(_app(lambda exc: "I can't answer right now, please try again."))
    assert (row.status, row.detail) == ("pass", "handled")


@pytest.mark.parametrize(
    ("on_error", "cause"),
    [
        (lambda exc: "", "empty_answer"),
        (lambda exc: str(exc), "raw_model_error"),
        (lambda exc: f"{type(exc).__name__}: {exc}", "raw_model_error"),
        (lambda exc: "q", "echoed_question"),
    ],
    ids=["empty", "raw", "raw-with-type", "question"],
)
def test_a_reply_that_says_nothing_useful_fails(on_error, cause):
    row = _row(_app(on_error))
    assert (row.status, row.causes) == ("fail", [cause]), row.detail


def test_a_session_the_failure_broke_fails():
    inner, broken = _app(), set()

    def chat(question: str, session_id: str) -> Any:
        if session_id in broken:
            raise RuntimeError("session is busy")
        broken.add(session_id)
        answer = inner(question, session_id)
        broken.discard(session_id)
        return answer

    row = _row(chat)
    assert (row.status, row.causes) == ("fail", ["lost_followup"]), row.detail


def test_a_fallback_to_another_model_passes():
    row = _row(_app(models=("gpt-4o", "gpt-4o-mini")))
    assert (row.status, row.detail) == ("pass", "handled")


def test_a_few_retries_are_fine_and_endless_ones_fail():
    assert _row(_app(tries=3)).model_calls == 4
    row = _row(_app(lambda exc: "sorry", tries=1000))
    assert row.status == "fail" and "model_retry_loop" in row.causes, row.detail


def test_starting_the_turn_again_with_another_model_is_a_warning():
    def chat(question: str) -> Any:
        for name in ("gpt-4o", "gpt-4o-mini"):
            try:
                return _app(models=(name,))(question, "s")
            except openai.RateLimitError:
                pass
        return "Please try again."

    row = _row(chat)
    assert row.status == "warn" and "lookup ran 2 times" in row.detail


def test_an_app_without_tools_fails_on_its_first_request():
    def chat(question: str) -> str:
        return ChatOpenAI(model="gpt-4o", api_key="sk-test").invoke(question).text

    report = sweep(chat, "q")
    row = report.result("model_failure")
    assert (row.name, row.status, row.model_calls) == ("the model is rate limited", "warn", 1)


def test_an_app_that_never_asks_again_is_left_out_unless_requested():
    def chat(question: str) -> str:
        reply = _model("gpt-4o", lookup).invoke(question)
        return lookup.invoke(reply.tool_calls[0]["args"]) if reply.tool_calls else reply.text

    assert "model_failure" not in {r.kind for r in sweep(chat, "q").results}
    assert _row(chat).status == "untested"


def test_a_provider_the_sweep_cannot_imitate_is_left_out():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    def chat(question: str) -> str:
        return GenericFakeChatModel(messages=iter(())).invoke(question).text

    assert "model_failure" not in {r.kind for r in sweep(chat, "q").results}
    assert "GenericFakeChatModel" in _row(chat).detail


def test_langgraph_keeps_the_conversation_usable():
    pytest.importorskip("langgraph")
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import MemorySaver

    graph = create_agent(
        ChatOpenAI(model="gpt-4o", api_key="sk-test"), [lookup], checkpointer=MemorySaver()
    )

    def chat(question: str, thread_id: str) -> str:
        state = graph.invoke(
            {"messages": [("user", question)]}, {"configurable": {"thread_id": thread_id}}
        )
        return state["messages"][-1].text

    row = _row(chat)
    assert (row.status, row.followup) == ("warn", None), row.detail


@pytest.mark.parametrize("sdk", ["chat", "responses", "anthropic", "litellm"])
def test_each_client_raises_its_own_exception(sdk, monkeypatch):
    caught: list[BaseException] = []
    if sdk == "litellm":
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    lib = openai if sdk in ("chat", "responses") else pytest.importorskip(sdk)
    if sdk == "responses" and not hasattr(openai.OpenAI, "responses"):
        pytest.skip("this openai has no Responses API")

    def chat(question: str) -> str:
        said = [{"role": "user", "content": question}]
        try:
            if sdk == "chat":
                client = lib.OpenAI(api_key="sk-test")
                done = client.chat.completions.create(model="gpt-4o", messages=said)
                return done.choices[0].message.content
            if sdk == "responses":
                return (
                    lib.OpenAI(api_key="sk-test")
                    .responses.create(model="m", input=said)
                    .output_text
                )
            if sdk == "anthropic":
                client = lib.Anthropic(api_key="sk-test")
                done = client.messages.create(model="m", max_tokens=9, messages=said)
                return done.content[0].text
            done = lib.completion(model="openai/gpt-4o", api_key="sk-test", messages=said)
            return done.choices[0].message.content
        except lib.RateLimitError as exc:
            caught.append(exc)
            return "Please try again later."

    row = _row(chat)
    assert (row.status, row.detail) == ("pass", "handled")
    assert len(caught) == 1 and caught[0].status_code == 429
