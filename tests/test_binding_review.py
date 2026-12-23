"""A tool call is scripted only where the binding is tied to a stub: strict OpenAI tools
bound before the sweep keep coverage, and a registry name doesn't vouch for another
function that shares it."""

import pytest

pytest.importorskip("langchain_openai")

from langchain_openai import ChatOpenAI  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_sweep_review_fixes import HumanMessage, ProviderModel, lookup  # noqa: E402


@pytest.mark.parametrize("prebound,strict", [(True, False), (True, True), (False, True)])
def test_prebound(prebound, strict):
    llm = ChatOpenAI(
        model="gpt-4o", api_key="offline", base_url="https://mock.invalid/v1", max_retries=0
    )

    def bind():
        return llm.bind_tools([lookup], strict=strict)

    cached = bind() if prebound else None

    def agent(question):
        model = cached or bind()
        msgs = [HumanMessage(question)]
        for _ in range(3):
            reply = model.invoke(msgs)
            msgs.append(reply)
            if not reply.tool_calls:
                return reply.content
            for c in reply.tool_calls:
                msgs.append(lookup.invoke({**c, "type": "tool_call"}))
        return "stop"

    report = sweep(agent, "q", include=["normal_call"], followup=False)
    assert report.result("normal_call").status == "pass", report.table()


def lookup_registered(order_id: str) -> str:
    """Look up a registered order."""
    return "registered"


lookup_registered.__name__ = "lookup"
TOOLS = {"lookup": lookup_registered}


@pytest.mark.parametrize("choice", ["required", "lookup", "auto"])
def test_separate_dispatcher(choice):
    called = []

    def lookup(order_id: str, region: str = "uk") -> str:
        """A different tool in a second agent."""
        called.append(order_id)
        return "other"

    def agent(question):
        a = ProviderModel().bind_tools([TOOLS["lookup"]])
        for c in a.invoke([HumanMessage(question)]).tool_calls:
            TOOLS[c["name"]](**c["args"])
        b = ProviderModel().bind_tools([lookup], tool_choice=choice)
        msg = b.invoke([HumanMessage(question)])
        if msg.tool_calls:
            return lookup(**msg.tool_calls[0]["args"])
        return msg.content

    report = sweep(
        agent, "q", tools_from=[__name__ + ":TOOLS"], followup=False, include=["normal_call"]
    )
    assert not called, report.table()


def _registered_with_default(order_id: str, region: str = "uk") -> str:
    """A registered lookup with an optional argument."""
    return "registered"


def _registered_catch_all(**kwargs) -> str:
    """A registered lookup that takes anything."""
    return "registered"


_registered_with_default.__name__ = "lookup"
_registered_catch_all.__name__ = "lookup"
TOOLS_DEFAULT = {"lookup": _registered_with_default}
TOOLS_CATCH_ALL = {"lookup": _registered_catch_all}


@pytest.mark.parametrize("registry", ["TOOLS_DEFAULT", "TOOLS_CATCH_ALL"])
@pytest.mark.parametrize("choice", ["required", "lookup", "auto"])
def test_a_registry_entry_doesnt_vouch_for_a_looser_namesake(registry, choice):
    called = []

    def lookup(order_id: str) -> str:
        """A different lookup in a second agent, with fewer arguments."""
        called.append(order_id)
        return "other"

    def agent(question):
        b = ProviderModel().bind_tools([lookup], tool_choice=choice)
        msg = b.invoke([HumanMessage(question)])
        if msg.tool_calls:
            return lookup(**msg.tool_calls[0]["args"])
        return msg.content

    report = sweep(
        agent,
        "q",
        tools_from=[f"{__name__}:{registry}"],
        followup=False,
        include=["normal_call"],
    )
    assert not called, report.table()


def _registered_positional_only(region: str, /, order_id: str) -> str:
    """A registered lookup with a positional-only argument."""
    return "registered"


def _registered_varargs(*args: str) -> str:
    """A registered lookup that takes positional arguments only."""
    return "registered"


_registered_positional_only.__name__ = "lookup"
_registered_varargs.__name__ = "lookup"
TOOLS_POSITIONAL_ONLY = {"lookup": _registered_positional_only}
TOOLS_VARARGS = {"lookup": _registered_varargs}


@pytest.mark.parametrize("registry", ["TOOLS_POSITIONAL_ONLY", "TOOLS_VARARGS", "TOOLS_CATCH_ALL"])
@pytest.mark.parametrize("choice", ["required", "lookup", "auto"])
def test_a_registry_entry_with_unnameable_parameters_vouches_for_nothing(registry, choice):
    """Positional-only and variadic parameters can't be matched to a schema, on either the
    exact-schema or the parameter-name path."""
    called = []

    def lookup(order_id: str) -> str:
        """A different lookup in a second agent."""
        called.append(order_id)
        return "other"

    def agent(question):
        b = ProviderModel().bind_tools([lookup], tool_choice=choice)
        msg = b.invoke([HumanMessage(question)])
        if msg.tool_calls:
            return lookup(**msg.tool_calls[0]["args"])
        return msg.content

    report = sweep(
        agent, "q", tools_from=[f"{__name__}:{registry}"], followup=False, include=["normal_call"]
    )
    assert not called, report.table()
