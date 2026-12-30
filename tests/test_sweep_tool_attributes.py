"""Stand-ins for tools_from functions carry the data an app attached to them."""

from __future__ import annotations

import functools
from typing import Any

import pytest

from agentprobe import Probe
from agentprobe.sweep import _plain_attributes, _stub_one


class Schema:
    title = "a class's own attributes stay on the class"


def _real(city: str) -> str:
    raise AssertionError("real tool code ran")


def _tool(is_async: bool = False) -> Any:
    if is_async:

        async def get_weather(city: str) -> str:
            return _real(city)
    else:

        def get_weather(city: str) -> str:  # type: ignore[misc]
            return _real(city)

    return get_weather


@pytest.mark.parametrize("is_async", [False, True])
def test_a_stand_in_carries_plain_data(is_async: bool) -> None:
    fn = _tool(is_async)
    fn.tool_info = {"tool_name": "get_weather", "tool_params": [{"name": "city", "required": True}]}
    fn.args_schema = Schema
    with Probe(enforce=False) as p:
        stub = _stub_one(p, fn, "get_weather")
    assert stub is not fn
    assert stub.tool_info == fn.tool_info
    stub.tool_info["tool_params"][0]["name"] = "changed"
    assert fn.tool_info["tool_params"][0]["name"] == "city"
    assert stub.args_schema is Schema


def test_nothing_that_could_reach_the_real_function_is_carried() -> None:
    fn = _tool()
    loop: list[Any] = []
    loop.append(loop)
    fn.original = _real
    fn.info = {"name": "w", "handler": {"nested": [_real]}}
    fn.owner = object()
    fn.loop = loop
    fn.partial = functools.partial(_real, "x")
    fn.name = "weather"
    assert _plain_attributes(fn) == {"name": "weather"}


def test_a_class_that_holds_the_real_function_is_not_carried() -> None:
    fn = _tool()

    class Info:
        handler = staticmethod(fn)

    class Later(Info):
        bound = functools.partial(fn, "x")

    fn.info, fn.nested, fn.schema = Info, {"use": [Later]}, Schema
    assert _plain_attributes(fn) == {"schema": Schema}


def test_data_that_shares_its_parts_is_read_quickly() -> None:
    fn = _tool()
    shared: Any = "x"
    for _ in range(15):
        shared = [shared] * 8  # 8 ** 15 paths, 15 lists
    fn.info = shared
    carried = _plain_attributes(fn)["info"]
    assert len(carried) == 8 and carried[0] is carried[7]


def test_a_class_or_an_object_without_attributes_adds_nothing() -> None:
    assert _plain_attributes(Schema) == {}
    assert _plain_attributes(len) == {}


def test_a_bound_method_carries_its_functions_data() -> None:
    class Tools:
        def get(self, city: str) -> str:
            return _real(city)

        get.tool_info = {"name": "get"}  # type: ignore[attr-defined]

    with Probe(enforce=False) as p:
        assert _stub_one(p, Tools().get, "get").tool_info == {"name": "get"}
