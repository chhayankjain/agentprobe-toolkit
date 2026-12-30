"""The arguments the sweep makes up stay within the schema's limits, and a tool that refuses
them is reported as not tested, not as real code that ran."""

from __future__ import annotations

from typing import Annotated, Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from pydantic import AfterValidator, Field, TypeAdapter  # noqa: E402

from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import _example, _variant, example_args, sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

RAN: list[Any] = []


def _even_team(name: str) -> str:
    if not name.startswith("team-"):
        raise ValueError("a team name starts with team-")
    return name


@tool
def by_age(age: Annotated[int, Field(ge=18)]) -> str:
    """Look up by age."""
    RAN.append(age)
    return "ok"


@tool
def by_team(name: Annotated[str, AfterValidator(_even_team)]) -> str:
    """Look up by team."""
    RAN.append(name)
    return "ok"


def _agent(the_tool: Any, *, handled: bool) -> Any:
    the_tool = the_tool.model_copy(update={"handle_validation_error": handled})
    model = ProviderModel().bind_tools([the_tool])

    def agent(question: str) -> str:
        messages: list[Any] = [HumanMessage(question)]
        for _ in range(5):
            reply = model.invoke(messages)
            if not reply.tool_calls:
                return str(reply.content)
            messages.append(reply)
            for call in reply.tool_calls:
                out = the_tool.invoke(call["args"])
                messages.append(ToolMessage(str(out), tool_call_id=call["id"]))
        return "stopped"

    return agent


def test_a_tool_with_a_minimum_runs_normally() -> None:
    RAN.clear()
    report = sweep(_agent(by_age, handled=True), "q", include=["normal_call"])
    assert [r.status for r in report.results] == ["pass", "pass"], report.table()
    assert RAN == []


@pytest.mark.parametrize("handled", [True, False])
def test_arguments_the_tool_refuses_are_a_gap_not_an_escape(handled: bool) -> None:
    """No schema can say what this validator wants."""
    RAN.clear()
    agent = _agent(by_team, handled=handled)
    report = sweep(agent, "q", include=["normal_call", "tool_fault", "stuck"])
    row = report.result("by_team: normal call")
    assert (row.status, row.causes) == ("untested", []), report.table()
    assert "a team name starts with team-" in row.detail
    assert "overrides={'by_team'" in row.detail
    assert not any("stopped early" in note for note in report.notes)
    fixed = sweep(agent, "q", include=["normal_call"], overrides={"by_team": {"name": "team-1"}})
    assert fixed.result("by_team: normal call").status == "pass"
    assert RAN == []


@pytest.mark.parametrize(
    "kind",
    [
        Annotated[int, Field(ge=18)],
        Annotated[int, Field(gt=18, lt=20)],
        Annotated[int, Field(le=-5)],
        Annotated[int, Field(ge=10, le=50, multiple_of=7)],
        Annotated[int, Field(multiple_of=5)],
        Annotated[float, Field(gt=0, lt=1)],
        Annotated[float, Field(gt=1.5, lt=1.6)],
        Annotated[float, Field(le=0.25)],
        Annotated[str, Field(min_length=8)],
        Annotated[str, Field(max_length=2)],
        Annotated[list[str], Field(min_length=3)],
        Annotated[set[str], Field(min_length=3)],
        Annotated[set[int], Field(min_length=2)],
        tuple[int, str],
        Annotated[int, Field(ge=18)] | None,
    ],
)
def test_example_arguments_satisfy_the_schema(kind: Any) -> None:
    adapter = TypeAdapter(kind)
    schema = adapter.json_schema()
    args = example_args({"type": "object", "required": ["x"], "properties": {"x": schema}})
    adapter.validate_python(args["x"])


@pytest.mark.parametrize(
    "item",
    [
        {"type": "string", "maxLength": 1},
        {"type": "string", "maxLength": 2},
        {"type": "string", "minLength": 6, "maxLength": 6},
        {"type": "string", "format": "date"},
        {"type": "string", "enum": ["a", "b", "c", "d", "e"]},
        {"type": "integer", "maximum": 1},
        {"type": "integer", "minimum": 2, "multipleOf": 2},
        {"type": "integer", "minimum": 3, "maximum": 7},
        {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5},
        {"anyOf": [{"const": "x"}, {"type": "integer", "minimum": 10}]},
        {"$ref": "#/$defs/Line"},
        {"allOf": [{"$ref": "#/$defs/Line"}]},
    ],
)
def test_unique_items_each_satisfy_their_schema(item: dict[str, Any]) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    line = {"type": "object", "required": ["n"], "properties": {"n": {"maximum": 4}}}
    line["properties"]["n"]["type"] = "integer"
    array = {"type": "array", "minItems": 5, "uniqueItems": True, "items": item}
    schema = {
        "type": "object",
        "required": ["x"],
        "properties": {"x": array},
        "$defs": {"Line": line},
    }
    args = example_args(schema)
    assert len(args["x"]) == 5
    check = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    check.validate(args)
    if item.get("format") == "date":  # the check does read the dates
        assert not check.is_valid({"x": [*args["x"], "2027-99-15"]})


def test_an_array_that_cannot_be_filled_does_not_hang() -> None:
    array = {"type": "array", "minItems": 10**9, "items": {"type": "string"}}
    assert len(example_args({"required": ["x"], "properties": {"x": array}})["x"]) == 100
    array = {**array, "uniqueItems": True, "items": {"type": "boolean"}}
    assert example_args({"required": ["x"], "properties": {"x": array}})["x"] == [True, False]


def test_the_second_call_of_a_batch_stays_within_the_length() -> None:
    schema = {"required": ["c"], "properties": {"c": {"type": "string", "maxLength": 4}}}
    other = _variant(schema, {"c": "test"})
    assert other is not None and other["c"] != "test" and len(other["c"]) <= 4


@pytest.mark.parametrize(
    "option",
    [{"max_tools": -1}, {"loop_cap": 0}, {"max_model_calls": 0}, {"loop_cap": 2.5}],
)
def test_limits_that_make_no_sense_are_refused(option: dict[str, Any]) -> None:
    with pytest.raises(ProbeError, match=next(iter(option))):
        sweep(_agent(by_age, handled=True), "q", **option)


@pytest.mark.parametrize(
    ("limits", "expected"),
    [({"maxItems": 1}, []), ({"minItems": 1}, [1]), ({"minItems": 2, "maxItems": 2}, [1, "test"])],
)
def test_a_tuple_gets_only_the_entries_it_needs(limits, expected):
    parts = [{"type": "integer"}, {"type": "string"}]
    assert _example({"type": "array", "prefixItems": parts, **limits}, {}) == expected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "integer", "minimum": 1, "maximum": 10**400}, 1),
        ({"type": "integer", "minimum": 10**400}, 10**400),
        ({"type": "integer", "minimum": 10**400 + 1, "multipleOf": 7}, None),
        ({"type": "number", "exclusiveMinimum": 0, "maximum": 10**400, "multipleOf": 0.1}, 1.0),
        ({"type": "number", "minimum": float("-inf"), "maximum": 0.25}, 0.0),
    ],
)
def test_limits_too_large_for_a_float(schema, expected):
    value = _example(schema, {})
    if expected is None:
        assert value > 10**400 and value % 7 == 0
    else:
        assert value == expected
