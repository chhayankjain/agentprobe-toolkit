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


def test_the_same_builtin_method_wrapped_twice_is_the_same_tool():
    items: list = []
    with probe(enforce=False) as p:
        p.wrap({"append": items.append})
        p.wrap({"append": items.append})  # a fresh built-in method object, same tool
        p.wrap([items.append])  # named by __name__, still the same tool


def test_builtin_methods_of_different_objects_are_different_tools():
    first: list = []
    second: list = []
    with probe(enforce=False) as p:
        p.wrap({"append": first.append})
        with pytest.raises(ProbeError, match="'append'"):
            p.wrap({"append": second.append})


def test_different_builtin_methods_of_one_object_are_different_tools():
    items: list = []
    with probe(enforce=False) as p:
        p.wrap({"add": items.append})
        with pytest.raises(ProbeError, match="'add'"):
            p.wrap({"add": items.extend})


def test_the_same_method_wrapper_wrapped_twice_is_the_same_tool():
    obj = object()
    with probe(enforce=False) as p:
        p.wrap({"describe": obj.__repr__})
        p.wrap({"describe": obj.__repr__})  # method-wrapper objects are fresh too
        with pytest.raises(ProbeError, match="'describe'"):
            p.wrap({"describe": object().__repr__})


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


def _two_langchain_lookups():
    pytest.importorskip("langchain_core")
    from langchain_core.tools import StructuredTool

    def lookup(key: str) -> str:
        return f"orders:{key}"

    def lookup_users(key: str) -> str:
        return f"users:{key}"

    first = StructuredTool.from_function(lookup, name="lookup", description="Orders.")
    second = StructuredTool.from_function(lookup_users, name="lookup", description="Users.")
    return first, second


def test_dict_keys_dont_rename_langchain_tools_and_the_error_says_so():
    first, second = _two_langchain_lookups()
    with probe(enforce=False) as p:
        with pytest.raises(ProbeError, match="'lookup'") as err:
            p.wrap({"orders_lookup": first, "users_lookup": second})
        message = str(err.value)
        # The advice must be one that works for LangChain tools, not the dict.
        assert "model_copy(update=" in message
        assert "p.wrap({" not in message
        assert p._known_tools == []


def test_the_suggested_langchain_rename_works():
    first, second = _two_langchain_lookups()
    with probe() as p:
        a, b = p.wrap([first, second.model_copy(update={"name": "lookup_2"})])
        assert (a.name, b.name) == ("lookup", "lookup_2")  # the names the model sees
        p.on("lookup_2").fail_first(1, with_="timeout")

        def agent():
            outcomes = []
            for tool in (a, b, b):
                try:
                    outcomes.append(tool.invoke({"key": "k"}))
                except Exception as exc:  # noqa: BLE001
                    outcomes.append(type(exc).__name__)
            return outcomes

        result = p.run(agent)
    assert result.raw_output == ["orders:k", "ToolCallTimeout", "users:k"]
    result.assert_called_times("lookup", 1)
    result.assert_called_times("lookup_2", 2)
