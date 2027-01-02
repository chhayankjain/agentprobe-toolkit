"""Data faults (#76): the real tool runs, and one thing in a copy of its output changes.
A fault counts only when the output changed, and the report says why when it didn't."""

from __future__ import annotations

import asyncio
import collections
import copy
import json
import pathlib
from importlib.resources import files

import pytest

from agentprobe.testing import SCHEMA_VERSION, ProbeError, ProbeGateError, probe, script

ORDER = {
    "status": "shipped",
    "user_id": 7,
    "total": 12.5,
    "shipped_at": "2026-12-30",
    "items": ["pen", "ink", "pad"],
    "user": {"name": "Ada", "address": {"city": "Turin"}},
}


def _call(configure, output=None, calls=1, **options):
    """Run a tool that returns *output* *calls* times; what the agent got, and the result."""
    kept = copy.deepcopy(ORDER) if output is None else output
    got = []
    with probe(enforce=False, **options) as p:
        tool = p.wrap({"get_order": lambda: kept})["get_order"]
        configure(p.on("get_order"))

        def agent(_):
            for _ in range(calls):
                got.append(tool())
            return "done"

        result = p.run(agent, "q")
    return got, result


def _without(key):
    return {k: v for k, v in ORDER.items() if k != key}


CHANGES = {
    "drops": (lambda s: s.drops("status"), _without("status")),
    "drops nested": (
        lambda s: s.drops("user.address.city"),
        {**ORDER, "user": {"name": "Ada", "address": {}}},
    ),
    "renames": (
        lambda s: s.renames("user_id", to="id"),
        {("id" if k == "user_id" else k): v for k, v in ORDER.items()},
    ),
    "renames nested": (
        lambda s: s.renames("user.name", to="full_name"),
        {**ORDER, "user": {"full_name": "Ada", "address": {"city": "Turin"}}},
    ),
    "renames over": (
        lambda s: s.renames("user_id", to="status", overwrite=True),
        {("status" if k == "user_id" else k): v for k, v in _without("status").items()},
    ),
    "retypes": (lambda s: s.retypes("total", to=str), {**ORDER, "total": "12.5"}),
    "nulls": (lambda s: s.nulls("shipped_at"), {**ORDER, "shipped_at": None}),
    "truncates": (lambda s: s.truncates("items", to=0), {**ORDER, "items": []}),
    "truncates to": (lambda s: s.truncates("items", to=2), {**ORDER, "items": ["pen", "ink"]}),
}


@pytest.mark.parametrize("form", ["dict", "json"])
@pytest.mark.parametrize("case", list(CHANGES))
def test_one_thing_changes_and_the_call_counts_as_injected(case, form):
    configure, expected = CHANGES[case]
    output = copy.deepcopy(ORDER) if form == "dict" else json.dumps(ORDER)
    (got,), result = _call(configure, output)
    assert type(got) is type(output)
    seen = json.loads(got) if form == "json" else got
    assert seen == expected and list(seen) == list(expected)  # the order of the fields too
    (call,), (scenario,) = result.calls, result.scenarios
    assert (scenario.status, scenario.injected, scenario.not_injected) == ("exercised", 1, [])
    assert call.injected and call.outcome == "returned" and call.rule_id == scenario.rule_id
    assert call.fault == scenario.description
    assert "'pen', 'ink', 'pad'" in call.original_value or form == "json"
    assert call.original_value != call.value
    assert output == (ORDER if form == "dict" else json.dumps(ORDER))  # the tool keeps its own


UNCHANGED = {
    "missing": (lambda s: s.drops("state"), None, "has no field 'state'"),
    "missing nested": (lambda s: s.nulls("user.mail"), None, "has no field 'user.mail'"),
    "missing parent": (lambda s: s.drops("buyer.name"), None, "has no field 'buyer'"),
    "parent is a list": (lambda s: s.drops("items.0"), None, "'items' has type list, not dict"),
    "already null": (lambda s: s.nulls("status"), {"status": None}, "no effect"),
    "already that type": (lambda s: s.retypes("user_id", to=int), None, "no effect"),
    "equal and of the same type": (
        lambda s: s.retypes("path", to=pathlib.PurePath),
        {"path": pathlib.PurePath("a")},
        "no effect",
    ),
    "short enough": (lambda s: s.truncates("items", to=3), None, "no effect"),
    "not a list": (lambda s: s.truncates("status", to=1), None, "'status' has type str, not list"),
    "can't be retyped": (lambda s: s.retypes("status", to=int), None, "ValueError"),
    "collision": (lambda s: s.renames("user_id", to="status"), None, "collision"),
    "plain text": (lambda s: s.drops("status"), "status: shipped", "isn't JSON"),
    "a JSON list": (lambda s: s.drops("status"), "[1, 2]", "the output has type list"),
    "no value": (lambda s: s.drops("status"), 42, "the output has type int"),
    "not JSON after": (lambda s: s.retypes("total", to=complex), '{"total": 1}', "TypeError"),
}


@pytest.mark.parametrize("case", list(UNCHANGED))
def test_an_output_that_cannot_change_reaches_the_agent_as_it_is_and_fails_the_gate(case):
    configure, output, reason = UNCHANGED[case]
    (got,), result = _call(configure, output)
    assert got == (ORDER if output is None else output)
    (call,), (scenario,) = result.calls, result.scenarios
    assert (scenario.status, scenario.injected) == ("not_exercised", 0)
    assert len(scenario.not_injected) == 1 and reason in scenario.not_injected[0]
    assert not call.injected and call.fault is None and call.rule_id is None
    assert call.original_value is None
    gate = result.gate()
    assert not gate.passed and reason in gate.failures[0]
    assert reason in result.summary() and reason in result.narrative()


def test_the_gate_raises_for_a_required_fault_only():
    def run(required):
        with probe() as p:
            tool = p.wrap({"get_order": lambda: dict(ORDER)})["get_order"]
            p.on("get_order").drops("state", required=required)
            p.run(lambda _: tool() and "done", "q")

    with pytest.raises(ProbeGateError, match="has no field 'state'"):
        run(True)
    run(False)


def test_a_call_without_the_field_uses_up_its_turn():
    outputs = [{"id": 1}, dict(ORDER), dict(ORDER)]
    got = []
    with probe(enforce=False) as p:
        tool = p.wrap({"get_order": lambda: outputs[len(got)]})["get_order"]
        p.on("get_order").drops("status", times=2)
        result = p.run(lambda _: [got.append(tool()) for _ in outputs] and "done", "q")
    assert got == [{"id": 1}, _without("status"), ORDER]
    (scenario,) = result.scenarios
    assert (scenario.status, scenario.injected, scenario.planned) == ("partially_exercised", 1, 2)
    assert [c.injected for c in result.calls] == [False, True, False]


def test_data_faults_take_their_place_in_the_sequence_of_rules():
    got, result = _call(
        lambda s: s.drops("status").nulls("total").returns("stale"),
        calls=4,
    )
    assert got == [_without("status"), {**ORDER, "total": None}, "stale", ORDER]
    assert [s.injected for s in result.scenarios] == [1, 1, 1]
    with pytest.raises(ProbeError, match="can never run"):
        _call(lambda s: s.drops("status", times=None).nulls("total"))


def test_every_call_changes_with_times_none_and_each_reason_is_kept_once():
    got, result = _call(lambda s: s.drops("status", times=None), calls=3)
    assert got == [_without("status")] * 3 and result.scenarios[0].injected == 3
    _, result = _call(lambda s: s.drops("state", times=None), calls=3)
    assert len(result.scenarios[0].not_injected) == 1


def test_a_tool_that_raises_keeps_its_exception_and_is_not_counted():
    def broken():
        raise KeyError("secret-order")

    with probe(enforce=False) as p:
        tool = p.wrap({"get_order": broken})["get_order"]
        p.on("get_order").drops("status")
        result = p.run(lambda _: tool(), "q")
    assert isinstance(result.exception, KeyError)
    (call,), (scenario,) = result.calls, result.scenarios
    assert not call.injected and scenario.status == "not_exercised"
    assert scenario.not_injected == ["the tool itself raised KeyError"]


def test_only_the_dicts_on_the_way_are_copied_and_their_type_stays():
    shared = {"city": "Turin"}
    output = collections.OrderedDict(home=shared, work=shared, tags=[1])
    (got,), _ = _call(lambda s: s.drops("home.city"), output)
    assert type(got) is collections.OrderedDict
    assert got == {"home": {}, "work": {"city": "Turin"}, "tags": [1]}
    assert output["home"] is output["work"] is shared and shared == {"city": "Turin"}


def test_a_dict_that_cannot_be_copied_reaches_the_agent():
    class Odd(dict):
        def __copy__(self):
            raise RuntimeError("private text")

    (got,), result = _call(lambda s: s.drops("status"), Odd(status=1))
    assert got == {"status": 1}
    assert result.scenarios[0].not_injected == ["the output can't be changed (RuntimeError)"]


def test_an_equal_value_of_another_type_is_a_change():
    (got,), result = _call(lambda s: s.retypes("paid", to=bool), {"paid": 1})
    assert got["paid"] is True and result.scenarios[0].injected == 1


@pytest.mark.parametrize("raises", [False, True])
def test_a_type_that_changes_its_argument_gets_a_copy(raises):
    class Emptying(list):
        def __init__(self, items):
            super().__init__(copy.deepcopy(items))
            items.pop()["n"] = 3
            if raises:
                raise ValueError

    kept = [{"n": 1}, {"n": 2}]
    output = {"items": list(kept)}
    (got,), result = _call(lambda s: s.retypes("items", to=Emptying), output)
    assert got == output == {"items": kept} and kept == [{"n": 1}, {"n": 2}]
    assert type(got["items"]) is (list if raises else Emptying)
    assert result.scenarios[0].injected == (0 if raises else 1)


@pytest.mark.parametrize("output", [[1, 2, 3], "[1, 2, 3]"])
def test_an_output_that_is_a_list_is_cut_without_a_path(output):
    (got,), result = _call(lambda s: s.truncates(to=1), output)
    assert got == ([1] if isinstance(output, list) else "[1]")
    assert result.scenarios[0].status == "exercised"


def test_json_keeps_its_characters():
    (plain,), _ = _call(lambda s: s.drops("a"), '{"a": 1, "b": "caf\\u00e9"}')
    (written,), _ = _call(lambda s: s.drops("a"), '{"a": 1, "b": "café"}')
    assert (plain, written) == ('{"b": "caf\\u00e9"}', '{"b": "café"}')


def test_an_async_tool():
    async def get_order():
        return dict(ORDER)

    async def main():
        with probe() as p:
            tool = p.wrap(get_order)
            p.on("get_order").drops("status")

            async def agent(_):
                assert await tool() == _without("status")
                return "done"

            return await p.arun(agent, "q")

    result = asyncio.run(main())
    result.assert_no_crash()  # the agent's own assertion failed if this does
    assert result.scenarios[0].status == "exercised" and result.calls[0].injected


def test_a_tool_that_returns_after_the_deadline_is_neither_changed_nor_counted():
    import threading

    release, done = threading.Event(), threading.Event()
    got = []

    def get_order():
        release.wait(10)
        return dict(ORDER)

    with probe(enforce=False) as p:
        tool = p.wrap(get_order)
        p.on("get_order").drops("status")

        def agent(_):
            got.append(tool())
            done.set()

        result = p.run(agent, "q", timeout=0.05)
        release.set()
        assert done.wait(10)
        assert result.still_running and got == [ORDER]
        assert p.scenarios()[0].status == "not_exercised" and not p.calls[0].injected


@pytest.mark.parametrize("response_format", ["content", "content_and_artifact"])
def test_a_langchain_tool_changes_before_the_message_is_made(response_format):
    pytest.importorskip("langchain_core")
    from langchain_core.tools import tool as as_tool

    artifact = object()

    @as_tool(response_format=response_format)
    def get_order(order_id: str):
        """Look up an order."""
        return dict(ORDER) if response_format == "content" else (dict(ORDER), artifact)

    messages = []
    with probe() as p:
        wrapped = p.wrap(get_order)
        p.on("get_order").drops("status")

        def agent(_):
            request = {"name": "get_order", "args": {"order_id": "42"}, "id": "c1"}
            messages.append(wrapped.invoke({**request, "type": "tool_call"}))
            return "done"

        p.run(agent, "q")
    assert json.loads(messages[0].content) == _without("status")
    assert messages[0].artifact is (None if response_format == "content" else artifact)


def test_a_renamed_secret_stays_out_of_the_report():
    secret = "correct-horse"
    output = {"user": "ada", "password": secret}
    (got,), result = _call(lambda s: s.renames("password", to="pw"), output)
    assert got == {"user": "ada", "pw": secret}
    report = json.dumps(result.to_dict()) + result.summary()
    assert secret not in report and "pw" in report
    (_,), open_result = _call(lambda s: s.renames("password", to="pw"), output, redact=False)
    assert secret in open_result.summary()


@pytest.mark.parametrize("value", ["correct-horse", 654321])
@pytest.mark.parametrize("form", [dict, json.dumps, lambda o: json.dumps(o, ensure_ascii=False)])
@pytest.mark.parametrize(
    "name", ["count", "full name", "!!!", "密碼", 'a"b', "c\\d", "it's", "x = y", '密碼"']
)
def test_a_secret_stays_hidden_under_any_new_name(name, form, value):
    def report(field):
        output = form({"user": "Zoë", field: value})  # not ASCII: dumped again as it was
        (got,), result = _call(lambda s: s.renames(field, to=name), output)
        assert (json.loads(got) if isinstance(got, str) else got)[name] == value
        return json.dumps(result.to_dict()) + result.summary()

    assert str(value) not in report("password")
    assert str(value) in report("nickname")  # the name alone hides nothing


@pytest.mark.parametrize("value", ["correct-horse", "it's \"correct-horse"])
@pytest.mark.parametrize("form", [str, json.dumps])
@pytest.mark.parametrize("name", ["pw", 'a"b', '密碼"', "it's"])
def test_a_secret_stays_hidden_in_an_answer_that_is_the_output(name, form, value):
    with probe(enforce=False) as p:
        tool = p.wrap({"get_order": lambda: {"user": "ada", "password": value}})["get_order"]
        p.on("get_order").renames("password", to=name)
        result = p.run(lambda _: form(tool()), "q")
    assert "correct-horse" in result.answer
    assert "correct-horse" not in json.dumps(result.to_dict()) + result.summary()


def test_a_rename_that_is_refused_hides_nothing():
    with probe(enforce=False) as p:
        tool = p.wrap({"check": lambda: {"status": "healthy"}})["check"]
        with pytest.raises(ProbeError):
            p.on("check").renames("password", to="status", times=0)
        result = p.run(lambda _: tool(), "q")
    assert "healthy" in result.summary()


@pytest.mark.parametrize("to", ["calls", "injected", "args", "value", "answer", "gate"])
def test_a_rename_to_a_name_of_the_report_leaves_the_report_whole(to):
    jsonschema = pytest.importorskip("jsonschema")
    schema = files("agentprobe").joinpath(f"schemas/result-{SCHEMA_VERSION}.json").read_text()
    secret = "correct-horse"
    with probe(enforce=False) as p:
        tool = p.wrap({"login": lambda **given: {"user": "ada", "password": secret}})["login"]
        p.on("login").renames("password", to=to)
        model = p.model(script.tool_call("login", {to: secret}))

        def agent(question):
            tool(**{to: secret})
            model.langchain().invoke(question["text"])
            return "done"

        result = p.run(agent, {"text": "q", to: secret})
    report = result.to_dict()
    jsonschema.validate(report, json.loads(schema))
    (call,) = report["observed"]["calls"]
    assert call["injected"] is True and report["observed"]["answer"] == "done"
    assert secret not in json.dumps(report)


@pytest.mark.parametrize("renamed", ["status", "password"])
@pytest.mark.parametrize("field", ["data", "metadata"])
def test_a_rename_hides_no_secret_further_in_from_the_redaction(renamed, field):
    output = json.dumps({renamed: "shipped", "user": {field: {"password": "correct-horse"}}})
    (_,), result = _call(lambda s: s.renames(renamed, to="data"), output)
    assert "correct-horse" not in json.dumps(result.to_dict()) + result.summary()


@pytest.mark.parametrize("order", [1, -1])
def test_a_secret_renamed_twice_stays_hidden_whatever_the_order(order):
    steps = [("password", "first"), ("first", "second"), ("second", "first")][::order]

    with probe(enforce=False) as p:
        tool = p.wrap({"get_order": lambda second: {"user": "ada"}})["get_order"]
        for path, to in steps:
            p.on("get_order").renames(path, to=to)
        result = p.run(lambda _: tool(second="correct-horse"), "q")
    assert "correct-horse" not in json.dumps(result.to_dict()) + result.summary()


@pytest.mark.parametrize(
    "path, to, other", [("num_password", "n", {}), ("password", "id", {"user_id": 7})]
)
def test_a_rename_hides_no_more_than_the_secret(path, to, other):
    output = {path: 654321, **other}
    (_,), result = _call(lambda s: s.renames(path, to=to), output)
    assert ("654321" in result.summary()) is (path == "num_password")
    assert not other or "'user_id': 7" in result.summary()


def test_the_narrative_and_the_report_tell_what_was_changed():
    _, result = _call(lambda s: s.drops("status"))
    assert "get_order returned its result with one change (injected)" in result.narrative()
    (call,) = result.to_dict()["observed"]["calls"]
    assert "'status': 'shipped'" in call["original_value"] and "'status'" not in call["value"]
    assert result.to_dict()["observed"]["scenarios"][0]["not_injected"] == []
    assert "[the tool returned {'status': 'shipped'" in result.summary()


@pytest.mark.parametrize(
    "configure",
    [
        lambda s: s.drops(""),
        lambda s: s.drops("user..name"),
        lambda s: s.drops(3),
        lambda s: s.drops("status", times=0),
        lambda s: s.renames("user.name", to="user.full_name"),
        lambda s: s.renames("user.name", to="name"),
        lambda s: s.renames("status", to=""),
        lambda s: s.retypes("total", to="str"),
        lambda s: s.truncates("items", to=-1),
        lambda s: s.truncates("items", to=True),
        lambda s: s.truncates("", to=1),
    ],
)
def test_a_fault_that_could_never_work_is_refused_when_declared(configure):
    with probe(enforce=False) as p:
        with pytest.raises(ProbeError):
            configure(p.on("get_order"))
        assert p.scenarios() == []
