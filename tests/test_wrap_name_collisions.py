"""p.wrap() rejects two different tools under one name (#177)."""

from __future__ import annotations

import pytest

from agentprobe.testing import ProbeError, probe


def _make_lookup(db):
    def lookup(key):
        return db.get(key)

    return lookup


def test_distinct_tools_with_one_name_in_one_list_raise_and_suggest_a_dict():
    orders, users = _make_lookup({"o": 1}), _make_lookup({"u": 2})
    with probe(enforce=False) as p:
        with pytest.raises(ProbeError, match="'lookup'") as err:
            p.wrap([orders, users])
    assert "dict" in str(err.value)


def test_lambdas_in_one_list_raise():
    with probe(enforce=False) as p:
        with pytest.raises(ProbeError, match="'<lambda>'"):
            p.wrap([lambda: 1, lambda: 2])


def test_the_same_collision_across_two_wrap_calls_raises():
    orders, users = _make_lookup({}), _make_lookup({})
    with probe(enforce=False) as p:
        p.wrap([orders])
        with pytest.raises(ProbeError, match="'lookup'"):
            p.wrap([users])


def test_a_dict_key_reused_for_a_different_tool_raises():
    with probe(enforce=False) as p:
        p.wrap({"search": _make_lookup({})})
        with pytest.raises(ProbeError, match="'search'"):
            p.wrap({"search": _make_lookup({})})


def test_a_dict_key_clashing_with_a_function_name_raises():
    orders, users = _make_lookup({}), _make_lookup({})
    with probe(enforce=False) as p:
        p.wrap(orders)
        with pytest.raises(ProbeError, match="'lookup'"):
            p.wrap({"lookup": users})


def test_the_same_callable_wrapped_twice_shares_one_identity():
    calls = []

    def lookup(key):
        calls.append(key)
        return key

    with probe() as p:
        a, b = p.wrap([lookup, lookup])
        (c,) = p.wrap([lookup])
        p.on("lookup").fail_first(1, with_="timeout")

        def agent():
            for fn in (a, b, c):
                try:
                    fn("k")
                except Exception:
                    pass

        result = p.run(agent)
    result.assert_called_times("lookup", 3)
    assert calls == ["k", "k"]  # the one fault hit the first call only


def test_the_same_bound_method_wrapped_twice_is_the_same_tool():
    class Service:
        def lookup(self, key):
            return key

    svc = Service()
    with probe(enforce=False) as p:
        p.wrap({"lookup": svc.lookup})
        p.wrap({"lookup": svc.lookup})  # a fresh bound-method object, same tool
        with pytest.raises(ProbeError, match="'lookup'"):
            p.wrap({"lookup": Service().lookup})  # another instance: a different tool


def test_a_rejected_call_leaves_the_probe_unchanged():
    orders, users = _make_lookup({}), _make_lookup({})

    def fresh(key):
        return key

    with probe(enforce=False) as p:
        with pytest.raises(ProbeError):
            p.wrap([fresh, orders, users])
        assert p._known_tools == []
        assert p._signatures == {}
        assert p._wrapped_by_name == {}
        # Nothing was claimed, so the names are still free.
        p.wrap({"fresh": fresh, "lookup": users})
        assert p._known_tools == ["fresh", "lookup"]


def test_an_unwrappable_item_rejects_the_whole_call():
    def fresh(key):
        return key

    with probe(enforce=False) as p:
        with pytest.raises(ProbeError, match="don't know how to wrap"):
            p.wrap([fresh, 42])
        assert p._known_tools == []


def test_distinct_dict_keys_get_independent_faults_and_call_records():
    orders = _make_lookup({"o1": "order"})
    users = _make_lookup({"u1": "user"})
    with probe() as p:
        tools = p.wrap({"orders_lookup": orders, "users_lookup": users})
        p.on("orders_lookup").fail_first(1, with_="timeout")

        def agent():
            outcomes = []
            for name, key in (
                ("users_lookup", "u1"),
                ("orders_lookup", "o1"),
                ("orders_lookup", "o1"),
            ):
                try:
                    outcomes.append(tools[name](key))
                except Exception as exc:  # noqa: BLE001
                    outcomes.append(type(exc).__name__)
            return outcomes

        result = p.run(agent)
    # The users call did not consume the orders fault.
    assert result.raw_output == ["user", "ToolCallTimeout", "order"]
    result.assert_called_times("orders_lookup", 2)
    result.assert_called_times("users_lookup", 1)


def test_langchain_tools_with_one_name_raise():
    pytest.importorskip("langchain_core")
    from langchain_core.tools import StructuredTool

    def lookup(key: str) -> str:
        return key

    first = StructuredTool.from_function(lookup, name="lookup", description="One.")
    second = StructuredTool.from_function(lookup, name="lookup", description="Two.")
    with probe(enforce=False) as p:
        p.wrap(first)
        p.wrap(first)  # the same tool again is fine
        with pytest.raises(ProbeError, match="'lookup'"):
            p.wrap(second)
