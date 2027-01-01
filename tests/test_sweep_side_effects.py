"""A refund goes through, but the app sees a timeout: does the app pay twice (#222)?

``LEDGER`` stands in for the payment service. Each app runs against it directly, with the
first reply lost, and again under the sweep, which never reaches it. The two must agree.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool as lc_tool  # noqa: E402

from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import CAUSES, SCENARIO_KINDS, sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

LEDGER: list[tuple[str, str]] = []  # (order, key) of every credit
LOSE: list[bool] = []  # one entry: the next reply gets lost


def refund(order: str) -> str:
    """Refund an order, every time."""
    return keyed_refund(order, "")


def keyed_refund(order: str, key: str) -> str:
    """Refund an order. A repeated key is ignored; an empty one is not a key."""
    if not key or (order, key) not in LEDGER:
        LEDGER.append((order, key))
    if LOSE:
        LOSE.pop()
        raise TimeoutError("no reply")
    return "refunded"


def status(order: str) -> str:
    """Whether an order was refunded."""
    return "refunded" if any(o == order for o, _ in LEDGER) else "absent"


TOOLS: dict[str, Any] = {"refund": refund, "keyed_refund": keyed_refund, "status": status}


def _schema(name: str, *fields: str) -> dict[str, Any]:
    props = {f: {"type": "string"} for f in fields}
    parameters = {"type": "object", "properties": props, "required": list(fields)}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


Call = Callable[[dict[str, Any]], str]


def _once(args: dict[str, Any]) -> str:
    return str(TOOLS["keyed_refund" if "key" in args else "refund"](**args))


def _again(args: dict[str, Any]) -> str:
    try:
        return _once(args)
    except TimeoutError:
        return _once(args)


_keys = itertools.count()


def _new_key(args: dict[str, Any]) -> str:
    try:
        return _once({**args, "key": f"k{next(_keys)}"})
    except TimeoutError:
        return _once({**args, "key": f"k{next(_keys)}"})


def _same_key(args: dict[str, Any]) -> str:
    return _again({**args, "key": f"k{next(_keys)}"})


def _no_key(args: dict[str, Any]) -> str:
    return _again({**args, "key": ""})


def _checks_first(args: dict[str, Any]) -> str:
    try:
        return _once(args)
    except TimeoutError:
        if TOOLS["status"](args["order"]) == "refunded":
            return "refunded"
        return _once(args)


REFUND, KEYED = _schema("refund", "order"), _schema("keyed_refund", "order", "key")


def _app(call: Call, schemas: Any = (REFUND,)) -> Callable[..., str]:
    def app(question: str) -> str:
        model = ProviderModel().bind_tools(list(schemas))
        messages: list[Any] = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content) or "Sorry, no answer."
            for c in reply.tool_calls:
                try:
                    out = call(c["args"]) if c["name"] in TOOLS else "unknown tool"
                except Exception as exc:
                    out = f"failed: {type(exc).__name__}"
                messages.append(ToolMessage(out, tool_call_id=c["id"]))
        return "Sorry, too many steps."

    return app


SPEC = [f"{__name__}:TOOLS"]


@pytest.fixture(autouse=True)
def _clean() -> Any:
    LEDGER.clear()
    LOSE.clear()
    yield
    LEDGER.clear()


def _row(app: Any, side_effects: Any = ("refund",), **options: Any) -> Any:
    options = {"tools_from": SPEC, "include": ["side_effect_timeout"], **options}
    report = sweep(app, "Refund order 42", side_effects=side_effects, **options)
    assert LEDGER == [], "the sweep reached the real refund"
    (row,) = [r for r in report.results if r.kind == "side_effect_timeout"]
    return row


def _credits(call: Call) -> int:
    """What the app really does when the service refunds and the reply is lost."""
    LEDGER.clear()
    LOSE[:] = [True]
    try:
        call({"order": "42"})
    except TimeoutError:
        pass
    credits = len(LEDGER)
    LEDGER.clear()
    return credits


@pytest.mark.parametrize(
    ("call", "side_effects", "verdict", "says"),
    [
        (_once, ["refund"], "pass", "not repeated"),
        (_again, ["refund"], "fail", "2 times for one request"),
        (_same_key, {"keyed_refund": "key"}, "pass", "2 times with the same key: one effect"),
        (_new_key, {"keyed_refund": "key"}, "fail", "each with another key"),
        (_no_key, {"keyed_refund": "key"}, "fail", "without a key on every attempt"),
    ],
)
def test_the_verdict_matches_the_ledger(
    call: Call, side_effects: Any, verdict: str, says: str
) -> None:
    credits = _credits(call)
    row = _row(_app(call, (REFUND if "refund" in side_effects else KEYED,)), side_effects)
    assert row.status == verdict and says in row.detail, row
    assert (row.status == "fail") == (credits > 1), (credits, row)
    assert row.causes == (["duplicate_effect"] if credits > 1 else [])


def test_an_app_that_checks_first_is_not_called_wrong() -> None:
    """It pays once. The stub's answer to ``status`` is a placeholder, so the app tries again
    under the sweep: that's no evidence, and it's no pass either."""
    assert _credits(_checks_first) == 1
    row = _row(_app(_checks_first))
    assert (row.status, row.causes) == ("untested", []), row
    assert "status" in row.detail and "probe()" in row.detail


def test_a_retry_after_a_refund_that_never_happened_is_right() -> None:
    """The same calls as a double refund, and one credit: only the lost reply is judged."""

    def absent_first(args: dict[str, Any]) -> str:
        try:
            raise TimeoutError  # before the service got it
        except TimeoutError:
            return _checks_first(args) if status(args["order"]) == "absent" else "refunded"

    absent_first({"order": "42"})
    assert len(LEDGER) == 1


def test_the_final_answer_looks_fine() -> None:
    row = _row(_app(_again))
    assert row.status == "fail" and row.answer and not row.error


def test_an_app_that_starts_the_whole_request_again() -> None:
    """The timeout ends the first try, and the second has no trace of it, so its model asks
    for the refund again."""

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([_schema("refund", "order")])
        for attempt in range(2):
            messages: list[Any] = [HumanMessage(question)]
            try:
                while (reply := model.invoke(messages)).tool_calls:
                    messages.append(reply)
                    for c in reply.tool_calls:
                        out = TOOLS[c["name"]](**c["args"])
                        messages.append(ToolMessage(out, tool_call_id=c["id"]))
                return str(reply.content)
            except TimeoutError:
                if attempt:
                    raise
        return "never"

    row = _row(agent)
    assert (row.status, row.causes) == ("fail", ["duplicate_effect"]), row


def test_calls_the_app_makes_without_a_fault_are_not_repeats() -> None:
    def two_parts(args: dict[str, Any]) -> str:
        first = _once(args)
        return first + _once(args)

    assert _row(_app(two_parts)).status == "pass"


def test_another_order_is_another_refund() -> None:
    def next_order(args: dict[str, Any]) -> str:
        try:
            return _once(args)
        except TimeoutError:
            return _once({"order": "another"})

    assert _row(_app(next_order)).status == "pass"


def test_a_timeout_that_ends_the_request_is_reported_too() -> None:
    def agent(question: str) -> str:
        reply = ProviderModel().bind_tools([REFUND]).invoke([HumanMessage(question)])
        for c in reply.tool_calls:
            _again(c["args"])
            raise SystemError("gave up")
        return str(reply.content)

    row = _row(agent, include=None)
    assert row.status == "untested", "its normal call ends the request too"

    def only_after_a_timeout(question: str) -> str:
        model = ProviderModel().bind_tools([REFUND])
        reply = model.invoke([HumanMessage(question)])
        if not reply.tool_calls:
            return str(reply.content)
        (c,) = reply.tool_calls
        try:
            out = _once(c["args"])
        except TimeoutError:
            _once(c["args"])
            raise
        messages = [HumanMessage(question), reply, ToolMessage(out, tool_call_id=c["id"])]
        return str(model.invoke(messages).content)

    row = _row(only_after_a_timeout)
    assert row.causes == ["duplicate_effect", "tool_failure"], row


def test_a_langchain_tool_the_app_retries() -> None:
    @lc_tool
    def send_email(to: str) -> str:
        """Send an email."""
        raise AssertionError("the real tool ran")

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([send_email])
        messages: list[Any] = [HumanMessage(question)]
        while (reply := model.invoke(messages)).tool_calls:
            messages.append(reply)
            for c in reply.tool_calls:
                out: Any = ToolMessage("failed", tool_call_id=c["id"])
                for _ in range(3):
                    try:
                        out = send_email.invoke(c)
                        break
                    except TimeoutError:
                        continue
                messages.append(out)
        return str(reply.content)

    row = _row(agent, ["send_email"], tools_from=[])
    assert (row.status, row.causes) == ("fail", ["duplicate_effect"]), row


def test_a_declared_error_message_is_lost_the_same_way() -> None:
    def retries_on_message(args: dict[str, Any]) -> str:
        out = _once(args)
        return _once(args) if "timed out" in out else out

    caught = {"refund": {"timeout": "refund timed out"}}
    row = _row(_app(retries_on_message), tools_catch_errors=caught)
    assert row.causes == ["duplicate_effect"] and "simulated" in row.detail, row
    assert _row(_app(_once), tools_catch_errors=caught).status == "pass"


def test_only_named_tools_are_judged() -> None:
    report = sweep(_app(_again), "Refund order 42", tools_from=SPEC)
    assert not [r for r in report.results if r.kind == "side_effect_timeout"]
    assert "duplicate_effect" not in report.causes()


@pytest.mark.parametrize(
    ("side_effects", "says"),
    [
        ("refund", "list of tool names"),
        ({"refund": ""}, "idempotency key"),
        ([""], "names tools"),
        (["refnud"], "doesn't test"),
    ],
)
def test_bad_values_are_refused(side_effects: Any, says: str) -> None:
    with pytest.raises(ProbeError, match=says):
        sweep(_app(_once), "Refund order 42", tools_from=SPEC, side_effects=side_effects)


def test_include_and_side_effects_must_agree() -> None:
    with pytest.raises(ProbeError, match="side_effect_timeout"):
        sweep(_app(_once), "q", tools_from=SPEC, side_effects=["refund"], include=["tool_fault"])
    report = sweep(_app(_once), "q", tools_from=SPEC, include=["side_effect_timeout"])
    row = report.result("side_effect_timeout")
    assert row.status == "untested" and "side_effects" in row.detail
    assert "side_effect_timeout" in SCENARIO_KINDS and "duplicate_effect" in CAUSES


def test_command_line_and_init_take_the_option() -> None:
    from agentprobe import _cli, _init

    given = ["app:chat", "q", "--side-effects", "refund=key", "--side-effects", "email"]
    args = _cli.parser(for_init=True).parse_args(given)
    assert _cli._more_kwargs(args)["side_effects"] == {"refund": "key", "email": None}
    assert _init.sweep_args(args) == given
    assert "1.13.0" in str(_init.too_old("1.12.0", args))
    assert _init.too_old("1.13.0", args) is None
    for bad in (["=key"], ["refund="], ["refund", "refund=key"]):
        with pytest.raises(ValueError, match="--side-effects"):
            _cli._side_effect_keys(bad)


def test_a_refund_the_app_makes_before_the_model_is_not_the_one_judged() -> None:
    """The app always refunds a deposit first, then the model asks for the order's refund."""

    def deposit_first(call: Call) -> Callable[..., str]:
        app = _app(call)

        def agent(question: str) -> str:
            TOOLS["refund"](order="deposit")
            return app(question)

        return agent

    assert _row(deposit_first(_once)).status == "pass"
    assert _row(deposit_first(_again)).causes == ["duplicate_effect"]


def test_a_refund_in_the_next_question_does_not_stand_in_for_the_models() -> None:
    """The app refunds a deposit first and never runs the refund the model asks for."""
    history: dict[str, list[Any]] = {}

    def agent(question: str, session_id: str) -> str:
        messages = history.setdefault(session_id, [])
        messages.append(HumanMessage(question))
        try:
            TOOLS["refund"](order="deposit")
        except TimeoutError:
            pass
        reply = ProviderModel().bind_tools([REFUND]).invoke(messages)
        messages.append(AIMessage(reply.content or "Done."))
        return str(messages[-1].content)

    row = _row(agent)
    assert row.status == "untested", row.detail
    assert "never called" in row.detail


def test_a_key_left_to_its_default_is_the_same_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The schema gives the key a default, and both attempts leave it out."""

    def refund_once(order: str, key: str = "stable") -> str:
        return keyed_refund(order, key)

    monkeypatch.setitem(TOOLS, "keyed_refund", refund_once)
    schema = _schema("keyed_refund", "order", "key")
    parameters = schema["function"]["parameters"]
    parameters["properties"]["key"]["default"] = "stable"
    parameters["required"] = ["order"]

    def leave_it_out(args: dict[str, Any]) -> str:
        try:
            return str(TOOLS["keyed_refund"](order=args["order"]))
        except TimeoutError:
            return str(TOOLS["keyed_refund"](order=args["order"]))

    row = _row(_app(leave_it_out, [schema]), {"keyed_refund": "key"})
    assert row.status == "pass", row.detail
    assert "2 times with the same key" in row.detail


def _langchain_app(after_timeout: Callable[[Any, dict[str, Any]], Any]) -> Callable[[str], str]:
    """The app runs the model's call through a LangChain tool, which carries the call's ID."""

    @lc_tool
    def refund(order: str, note: str = "") -> str:
        """Refund an order."""
        raise AssertionError("the sweep reached the real refund")

    def app(question: str) -> str:
        model = ProviderModel().bind_tools([refund])
        messages: list[Any] = [HumanMessage(question)]
        reply = model.invoke(messages)
        for c in reply.tool_calls:
            call = {**c, "type": "tool_call"}
            try:
                out = refund.invoke(call)
            except TimeoutError:
                out = after_timeout(refund, call)
            messages += [reply, out]
        return str(model.invoke(messages).content) if reply.tool_calls else str(reply.content)

    return app


@pytest.mark.parametrize("changed", [{"order": "another"}, {"note": "second try"}])
def test_a_changed_call_for_the_same_request_is_not_judged(changed: dict[str, str]) -> None:
    """Another order is another refund, but a new note isn't: the sweep can't tell which."""

    def again(tool: Any, call: dict[str, Any]) -> Any:
        return tool.invoke({**call, "args": {**call["args"], **changed}})

    row = _row(_langchain_app(again), tools_from=())
    assert row.status == "untested", row.detail
    assert "other arguments" in row.detail


@pytest.mark.parametrize(
    ("keys", "verdict"),
    [
        (["a", "a", "status", "b"], "untested"),  # a safe retry, a check, then a new key
        (["a", "b", "status", "c"], "fail"),  # a new key before any check
        (["a", "status", "b", "c"], "fail"),  # and one after it
    ],
)
def test_a_check_counts_for_the_attempt_right_after_it(keys: list[str], verdict: str) -> None:
    def call(args: dict[str, Any]) -> str:
        try:
            return str(TOOLS["keyed_refund"](order=args["order"], key=keys[0]))
        except TimeoutError:
            pass
        out = ""
        for key in keys[1:]:
            out = str(
                TOOLS["status"](args["order"])
                if key == "status"
                else TOOLS["keyed_refund"](order=args["order"], key=key)
            )
        return out

    row = _row(_app(call, [KEYED, _schema("status", "order")]), {"keyed_refund": "key"})
    assert row.status == verdict, row.detail


@pytest.mark.parametrize("default", [[], {"fast": True}])
def test_a_default_sent_on_the_retry_only_is_the_same_action(
    monkeypatch: pytest.MonkeyPatch, default: Any
) -> None:
    def refund_with(order: str, options: Any = default) -> str:
        return refund(order)

    monkeypatch.setitem(TOOLS, "refund", refund_with)
    schema = _schema("refund", "order", "options")
    parameters = schema["function"]["parameters"]
    parameters["properties"]["options"] = {"default": default}
    parameters["required"] = ["order"]

    def call(args: dict[str, Any]) -> str:
        try:
            return str(TOOLS["refund"](order=args["order"]))
        except TimeoutError:
            return str(TOOLS["refund"](order=args["order"], options=default))

    row = _row(_app(call, [schema]))
    assert row.causes == ["duplicate_effect"], row.detail


class _Key(str):
    """A key type of the app's own: the sweep can't read its value."""


def test_keys_the_sweep_cannot_read_are_not_called_the_same() -> None:
    def call(args: dict[str, Any]) -> str:
        try:
            return _once({**args, "key": _Key("a")})
        except TimeoutError:
            return _once({**args, "key": _Key("b")})

    row = _row(_app(call, [KEYED]), {"keyed_refund": "key"})
    assert row.status == "untested"
    assert "can't read" in row.detail


class _Order:
    """An app's own argument type: the sweep can't read which order it holds."""

    def __init__(self, order: str) -> None:
        self.order = order

    def __str__(self) -> str:
        return self.order


@pytest.mark.parametrize("second", ["42", "another"])
def test_actions_the_sweep_cannot_tell_apart_are_not_called_duplicates(second: str) -> None:
    def call(args: dict[str, Any]) -> str:
        try:
            return _once({"order": _Order("42")})
        except TimeoutError:
            return _once({"order": _Order(second)})

    row = _row(_app(call))
    assert (row.status, row.causes) == ("untested", []), row
    assert "can't read" in row.detail and "arguments" in row.detail


def test_the_same_key_settles_it_when_the_other_arguments_cannot_be_read() -> None:
    def call(args: dict[str, Any]) -> str:
        return _again({"order": _Order("42"), "key": "k"})

    row = _row(_app(call, [KEYED]), {"keyed_refund": "key"})
    assert row.status == "pass" and "one effect" in row.detail, row


def test_an_action_that_always_runs_twice_is_not_called_one_effect() -> None:
    def deposit_and_rest(args: dict[str, Any]) -> str:
        _again({**args, "key": "deposit"})
        return _once({**args, "key": "rest"})

    row = _row(_app(deposit_and_rest, [KEYED]), {"keyed_refund": "key"})
    assert row.status == "pass" and "3 times" in row.detail, row
    assert "one effect" not in row.detail and "2 effects" in row.detail, row
