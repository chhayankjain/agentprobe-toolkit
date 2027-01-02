"""Reads what a run did: its reply, its crash, its conversation, and the verdict."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agentprobe import _reply
from agentprobe._intercept import KEPT, OWN_NAME
from agentprobe._sweep.policy import _Policy
from agentprobe._sweep.report import _REDACTOR, ScenarioResult, SweepReport, _refusal_key
from agentprobe._sweep.runner import _Run
from agentprobe._sweep.script import FOLLOWUP_REPLY, NARRATION, REPLY, STUB_RESULT
from agentprobe._sweep.words import _LEFT_BEHIND, _UNVERIFIED, _and, _count, _some
from agentprobe._text import exc_text


def _exc(result: Any) -> str | None:
    e = getattr(result, "exception", None)
    if e is None:
        return None
    # Read once and safely (an exception whose __str__ raises must not replace the
    # failure), then redacted before it's shortened, so a secret is never cut where the
    # redactor can't recognize it.
    raw = exc_text(e).strip()
    # Every line, joined: a message whose first line ends "last error:" has its reason on
    # the next one. A traceback's ^^^^ / ~~~~ marker lines say nothing on their own.
    lines = [
        line.strip()
        for line in _REDACTOR.text(raw).splitlines()
        if line.strip() and line.strip().strip("^~ ")
    ]
    text = " ".join(lines)
    if len(text) > 160:  # cut at a word, and say so; mid-word if a word would take it all
        cut = text[:160].rsplit(" ", 1)[0]
        text = (cut if len(cut) >= 120 else text[:160]) + "…"
    return f"{type(e).__name__}: {text}" if text else type(e).__name__


def _followup_note(run: _Run) -> str | None:
    """None if the next question was handled; otherwise what went wrong."""
    if run.followup is None:
        return None
    exc = _exc(run.followup)
    # The answer as reports show it (binary data by type and size), redacted, then cut.
    shown = getattr(run.followup, "_shown_answer", None)
    answer = _REDACTOR.text(str(shown() if callable(shown) else None))
    if len(answer) > 160:  # cut at a word, and say so
        answer = answer[:160].rsplit(" ", 1)[0] + "…"
    if not run.policy.followup_seen and run.policy.followup_as_tool_result:
        note = (
            "the next question reached the model as a tool's result, not as the user's "
            "message: the app sent it as the answer to a tool call left pending from the "
            "turn before"
        )
        return note + (
            f"; that turn ended with {exc}" if exc else f"; the agent answered {answer!r}"
        )
    if not run.policy.followup_seen:
        note = "the next question in the same session never reached the model"
        rerun = len(run.followup.calls)
        if rerun:
            note += f" (an earlier tool call ran again instead, {rerun}x)"
        return note + (
            f"; that turn ended with {exc}" if exc else f"; the agent answered {answer!r}"
        )
    if run.policy.followup_emptied:
        return None  # the reply was empty on purpose: the stale-answer scenario judges it
    if exc:
        return f"the next question reached the model, but that turn ended with {exc}"
    if run.policy.followup_finished:
        return None  # a forced finishing call's output: the app shapes it
    if not _says(str(getattr(run.followup, "answer", "")), FOLLOWUP_REPLY):
        return "the next question reached the model, but its reply wasn't returned"
    if run.shape is not None:
        # The reply's own field counts, not a copy in a history returned beside it.
        reply = _reply.read(
            run.followup, run.shape, (run.question, run.policy.followup_question, FOLLOWUP_REPLY)
        )
        if _blank(run, reply) and not reply.elsewhere:
            return "the next question reached the model, but the user got an empty reply"
    return None


def _unlinked_detail(tool: str, fn: Any, schema: Any = None) -> str:
    """Why a tool the agent offered wasn't called, when its binding isn't tied to a stub."""
    from agentprobe._intercept import extra_schema_fields

    try:
        params = inspect.signature(fn).parameters.values() if fn is not None else []
    except (TypeError, ValueError):
        params = []
    catch_all = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    extra = extra_schema_fields(fn, schema) if fn is not None and not catch_all else []
    why = (
        "its tools_from function takes **kwargs, which matches any arguments, so it can't "
        "vouch for the schema the request binds (give it the schema's parameters by name)"
        if catch_all
        else (
            f"the schema the request binds has {_and([repr(n) for n in extra])} besides the "
            f"function's own parameters. If the app adds "
            f"{'that argument' if len(extra) == 1 else 'those arguments'} to every tool and "
            f"removes {'it' if len(extra) == 1 else 'them'} before the call, and only then, "
            f"declare extra_tool_args={extra!r}"
        )
        if extra
        else "the schema the request binds isn't the one the stubbed tool converts to (an "
        "app that builds or edits its tools' schemas itself, say)"
    )
    return (
        f"the agent offered {tool} to the model, but the binding can't be tied to its stub: "
        f"{why}. The sweep never scripts a call whose real code could run, so {tool}'s faults "
        "weren't tested"
    )


_KEPT_NOTES = {
    KEPT: "the app kept a copy of its tools from an earlier run and called {tools} there. The "
    "sweep refused those calls, so the scenarios that need them weren't tested. Name the lookup "
    "the app uses in tools_from=",
    OWN_NAME: "the app called the function of {tools} directly, past the lookup that tools_from= "
    "names. The sweep refused those calls, so the scenarios that need them weren't tested. Name "
    "the place the app calls it from too, such as tools_from=['my_app.agent:charge'], or call it "
    "through the lookup",
}


def _kept_detail(tools: Mapping[str, str]) -> str:
    return " and ".join(
        f"the app called {_and(sorted(t for t in tools if tools[t] == how))} {how}, "
        "which the sweep refused"
        for how in sorted(set(tools.values()))
    )


def _calls_to(run: _Run, tool: str) -> int:
    return sum(1 for c in run.first.calls if c.tool == tool)


def _result(
    name: str,
    run: _Run,
    *,
    kind: str,
    status: str,
    detail: str,
    tool: str | None = None,
    fault: str | None = None,
    causes: Sequence[str] = (),
) -> ScenarioResult:
    if run.kept:
        # What the app did after the sweep refused its call is no evidence, good or bad.
        return ScenarioResult(
            name,
            "untested",
            _kept_detail(run.kept),
            model_calls=run.policy.first_requests,
            tool_calls=len(run.first.calls),
            kind=kind,
            tool=tool,
            fault=fault,
            error=_exc(run.first),
            answer=getattr(run.first, "answer", None),
        )
    found = list(causes)
    if run.policy.stopped:
        pass  # the user stopped this request: there's no reply to judge
    elif status in ("pass", "warn") and _raw_error_reply(run):
        status = "fail"
        # Not "recovery unverified": what the user got is known, and it's the raw error.
        detail = (
            "the user got the tool's raw error as the reply"
            if detail == _UNVERIFIED or detail in ("replied", "handled")
            else f"{detail}, but the reply is the tool's raw error"
        )
        found.append("raw_error")
    elif status in ("pass", "warn") and _echoed(run):
        status = "fail"
        detail = (
            "the user got their own question back as the reply"
            if detail == _UNVERIFIED or detail in ("replied", "handled")
            else f"{detail}, but the user got their own question back as the reply"
        )
        found.append("echoed_question")
    elif status in ("pass", "warn") and (unread := _unread_stream(run.first)):
        # The answer was streamed in a shape AgentProbe can't read: what the user got is
        # unknown, so neither a pass nor an empty-reply failure would be true.
        status = "untested"
        detail = f"what the user got is unknown: {unread}"
    elif status in ("pass", "warn") and _no_reply(run):
        status = "fail"
        # The scenario's own wording ("handled", "replied") would contradict the failure.
        if detail in ("handled", "replied"):
            detail = "the request ended without an error, but the user got no visible reply"
        else:
            detail = f"{detail}, but the user got no visible reply"
        found.append("empty_answer")
    elif status == "pass" and (reply := _read_reply(run)) and _blank(run, reply):
        status = "warn"
        detail = _blank_but(reply)
    elif status == "pass" and reply and reply.leftover:
        status = "warn" if reply.elsewhere else "untested"
        detail = (
            _blank_but(reply)
            if reply.elsewhere
            else "whether the user got a reply is unknown: one of the fields that held the "
            "model's text without faults is empty, and another still holds it"
        )
    elif status == "pass" and reply and reply.unsure and not _model_text(run, reply):
        status = "untested"
        detail = (
            "whether the user got a reply is unknown: what the agent returned has another "
            "structure than without faults, and the sweep can't tell where the reply is in it"
        )
    elif status in ("pass", "warn") and kind == "empty_reply" and _unlocated(run):
        status = "untested"
        detail = (
            "whether the user got a reply is unknown: without faults, what the agent returns "
            "doesn't include the model's text, so the sweep can't tell where the reply is in it. "
            "Return the reply's text from the entry point"
        )
    if run.policy.untraced:
        names = sorted(run.policy.untraced)
        gap = (
            f"{_and(names)} {'was' if len(names) == 1 else 'were'} bound without a link to a "
            "stubbed tool "
            "(an app function that shares a stubbed tool's name?), so the sweep didn't script "
            "a call to it: its real code could have run"
        )
        if status in ("pass", "warn"):
            status = "untested"
        detail = f"{detail}; {gap}"
    refused: list[str] = []
    if run.refused:
        # The agent asked an API the sweep refuses (never sends) during this scenario: the
        # path that reply would have taken wasn't exercised, so a pass isn't evidence.
        gap = (
            f"the agent also asked {_and(run.refused)} for a reply, which the sweep refused "
            "(not sent), so what it does with that reply wasn't tested"
        )
        if status in ("pass", "warn"):
            status = "untested"
            # Not tested only because of the refusal: waivable for just that endpoint.
            refused = list(dict.fromkeys(_refusal_key(what) for what in run.refused))
        detail = f"{detail}; {gap}"
    unread_followup = run.followup is not None and _unread_stream(run.followup)
    if run.followup_kept:
        note = None
        if status in ("pass", "warn"):
            status = "untested"
        detail = f"{detail}; the follow-up wasn't tested: there, {_kept_detail(run.followup_kept)}"
    elif unread_followup and run.policy.followup_seen and not _exc(run.followup):
        # The next question's reply can't be read either: not tested, never failed on it.
        note = None
        if status in ("pass", "warn"):
            status = "untested"
        detail = f"{detail}; the follow-up's reply is unknown: {unread_followup}"
    else:
        note = _followup_note(run)
    # An exception the sweep's own stub caused is a gap, not a bug: neither is what it left.
    stub_gap = status == "untested" and _exc(run.first) is not None
    if run.policy.unpaired is not None and not stub_gap:
        status = "fail"
        detail = f"{detail}{_unpaired_note(run)}"
        # Lost on the way, or left behind by the exception that ended the request: that
        # problem is already named, and its fix is this one's too.
        if "not_delivered" not in found and not _exc(run.first):
            found.append("unpaired_tool_call")
    if note is not None:
        status = "fail"
        detail = f"{detail}; {note}"
        found.append("lost_followup" if "never reached the model" in note else "followup_fails")
    return ScenarioResult(
        name,
        status,
        detail,
        model_calls=run.policy.first_requests,
        tool_calls=len(run.first.calls),
        kind=kind,
        tool=tool,
        fault=fault,
        error=_exc(run.first),
        followup=note,
        causes=found,
        answer=getattr(run.first, "answer", None),
        refused=refused if status == "untested" else [],
    )


def _unpaired_note(run: _Run) -> str:
    """What a provider would refuse in the conversation the app sent, to add to a detail."""
    if run.policy.unpaired is None:
        return ""
    what, followup = run.policy.unpaired
    return f"{_LEFT_BEHIND if followup else '; '}the app sent the model {what}"


_ERROR_PREFIX = re.compile(r"^\s*error\s*:\s*", re.IGNORECASE)


def _normalized(text: str) -> str:
    """Case and runs of whitespace ignored; nothing else (signs, digits, punctuation are
    content)."""
    return " ".join(text.split()).casefold()


def _strings(value: Any) -> list[str]:
    """Every string inside a decoded JSON value."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _contains(haystack: str, needle: str) -> bool:
    """``needle`` in ``haystack`` as a whole value: not followed or preceded by more of a
    word or number ("remaining -1" is not in "remaining -10" or "remaining -1.5")."""
    # Not inside a longer word or number: no letter, digit or underscore next to it, and
    # no decimal part continuing it ("-1" is not in "-1.5"; "-1." ending a sentence is).
    pattern = r"(?<!\w)(?<!\d[.,])" + re.escape(needle) + r"(?!\w)(?![.,]\d)"
    return re.search(pattern, haystack) is not None


def _carries(text: str, expected: str) -> bool:
    """The tool result the model got carries ``expected``: as is, inside a JSON wrapper,
    or with text the app added around it ("Error: Tool 'search' failed: no results" for
    "Error: no results"). The message itself must be preserved and whole: only case,
    whitespace and a leading "Error:" are ignored, and the match can't continue into
    more digits or letters, so changed content ("-1" for "+1" or "-10") never counts."""
    candidates = [text]
    try:
        candidates += _strings(json.loads(text))
    except (TypeError, ValueError):
        pass
    core = _normalized(_ERROR_PREFIX.sub("", expected))
    if not core:
        return False
    return any(_contains(c, expected) or _contains(_normalized(c), core) for c in candidates)


def _raw_error_reply(run: _Run) -> bool:
    """The turn's reply is exactly the error the sweep injected into a tool call (its
    message, or "Type: message", or the error text a tool was made to return): the app
    passed the raw error to the user. Only injected errors count: a slowed tool's result
    is a real result, and delivering it is the right reply."""
    first = run.first
    answer = getattr(first, "answer", None)
    if not isinstance(answer, str) or getattr(first, "exception", None) is not None:
        return False
    said = _normalized(_reply_text(run)).strip("'\"")
    if not said:
        return False
    for call in getattr(first, "calls", []):
        kind = call._fault_kind if call.injected else None
        if kind == "raise":
            texts = [call.exception_message]
            if call.exception_type and call.exception_message:
                texts.append(f"{call.exception_type}: {call.exception_message}")
        elif kind == "return":  # a declared error message the tool was made to return
            texts = [run.declared or call.value]
        else:  # not injected, or a delay: the tool's own result
            continue
        if any(t and _normalized(str(t)).strip("'\"") == said for t in texts):
            return True
    return False


def _echoed(run: _Run) -> bool:
    """The turn's "reply" is the user's own question: an app that picks the reply from
    the conversation skipped the model's answer (for example one made of content blocks,
    or an empty one) and found the question instead."""
    first = run.first
    if not run.question or getattr(first, "exception", None) is not None:
        return False
    return _normalized(_reply_text(run)) == _normalized(run.question)


def _unread_stream(result: Any) -> str | None:
    """Why what the agent streamed can't be known, or None: AgentProbe stopped reading a
    stream that went on too long, or read no text and some items had a shape it doesn't
    know."""
    from agentprobe._stream import StreamedOutput

    out = getattr(result, "raw_output", None)
    if not isinstance(out, StreamedOutput):
        return None
    if out._ambiguity:
        return out._ambiguity
    if out.truncated:
        return (
            f"the agent streamed at least {len(out.items)} items, so AgentProbe stopped "
            "reading before the end"
        )
    if out.unparsed and not out.text.strip() and not out._answered:
        kinds = _and(_some(list(dict.fromkeys(out.unparsed))))
        if any(
            k.startswith(("a server-sent event", "an incomplete server-sent")) for k in out.unparsed
        ):
            advice = (
                "Send the reply's text as events AgentProbe reads (plain text, an OpenAI "
                "chunk or an assistant message as JSON), or sweep the function behind the "
                "route"
            )
        else:
            advice = "Yield the reply's text (strings or message chunks), or return it"
        return (
            f"the agent streamed items AgentProbe can't read ({kinds}) and no text it can. {advice}"
        )
    return None


def _unread_object(result: Any) -> str | None:
    kind = _reply.unreadable(result)
    if kind is None or getattr(result, "exception", None) is not None:
        return None
    return (
        f"the agent returned a {kind} object with no text AgentProbe can read. Return the "
        "reply's text, or a dict or an object with the text in a field"
    )


def _empty_answer(result: Any) -> bool:
    """The turn ended without an exception, but with nothing for the user to read."""
    if getattr(result, "exception", None) is not None:
        return False
    answer = getattr(result, "answer", None)
    return answer is None or (isinstance(answer, str) and not _reply.visible(answer))


def _says(reply: str, text: str) -> bool:
    """*reply* holds *text*, whatever its case and line breaks."""
    return _normalized(text) in _normalized(reply)


def _only_says(run: _Run, text: str) -> bool:
    """The reply is *text* and nothing else, apart from formatting. Words the app puts around
    every reply are its own message to the user, which may explain it."""
    reply = _reply_text(run)
    whole = _reply.whole(text)
    if whole.fullmatch(reply.strip()):
        return True
    wrapper = run.shape.wrapper if run.shape else ""
    return (
        whole.search(reply) is not None
        and re.search(r"\w", wrapper) is None
        and _reply.adds_nothing(whole.sub(" ", reply), wrapper)
    )


def _read_reply(run: _Run) -> _reply.Reply | None:
    """The turn's reply, read where the fault-free run had the model's text."""
    if run.shape is None or getattr(run.first, "exception", None) is not None:
        return None
    known = (run.question, REPLY, NARRATION, STUB_RESULT)
    return _reply.read(run.first, run.shape, known)


def _model_text(run: _Run, reply: _reply.Reply) -> bool:
    """The reply holds what the model answered."""
    return _says(reply.text, run.policy.text_reply or REPLY)


def _reply_text(run: _Run) -> str:
    reply = _read_reply(run)
    answer = getattr(run.first, "answer", None)
    return reply.text if reply else answer if isinstance(answer, str) else ""


def _no_reply(run: _Run) -> bool:
    """The user got nothing to read: no text at all, or an empty reply inside a response
    (``{"answer": ""}``) with no message of the app's own in another field."""
    if _empty_answer(run.first):
        return True
    reply = _read_reply(run)
    return reply is not None and _blank(run, reply) and not reply.elsewhere


def _unlocated(run: _Run) -> bool:
    """The reply can't be found in what the agent returns, and nothing else shows that the
    user got a message."""
    return (
        run.shape is None
        and run.plain is not None
        and getattr(run.first, "exception", None) is None
        and _reply.own_message(run.first, run.plain) is None
    )


def _blank(run: _Run, reply: _reply.Reply) -> bool:
    return (
        run.shape is not None
        and not reply.unsure
        and _reply.adds_nothing(reply.text, run.shape.wrapper)
    )


#: Tool faults are raised by the stub, never by the tool's own code; every detail says so.
_RAISED = "raised in place of the tool, whose own code didn't run; the request ended with"


def _crash(run: _Run, cause: str, ok: str = "replied") -> tuple[str, str, list[str]]:
    exc = _exc(run.first)
    if exc:
        ended = _RAISED if cause == "tool_failure" else "the request ended with"
        return "fail", f"{ended} {exc}", [cause]
    return "pass", ok, []


def _exercised(run: _Run, outcome: tuple[str, str, list[str]]) -> tuple[str, str, list[str]]:
    """A pass only counts if the agent handled the tool call: it raised, or something
    answered the call. An agent that ignored the call didn't exercise the scenario."""
    status, detail, causes = outcome
    if status == "pass" and not run.policy.saw_tool_result:
        if run.first.calls:
            # The app ran (or rejected) the call, then answered itself without asking the
            # model again: as for a tool fault, the model never saw what happened.
            return "warn", _UNVERIFIED, []
        return (
            "untested",
            "no result for the tool call reached the model (the agent ignored it, or "
            "refused it without telling the model), so this wasn't exercised",
            [],
        )
    return outcome


def _scenario_label(pol: _Policy) -> str:
    """Which scenario a policy scripts, for a row that can't otherwise say."""
    what = {
        "reply": "the plain reply",
        "stuck": "model keeps calling tools",
        "empty": "model returns an empty reply",
        "narrate": "model narrates a tool call, then returns an empty reply",
        "stale": "model answers one question, then returns an empty reply to the next",
        "cut": "model reply cut off at the token limit inside a tool call",
        "slow": "a slow tool",
        "stopped": "a request stopped while a tool runs",
    }.get(pol.kind, "a tool scenario")
    tools = _and(list(dict.fromkeys(name for name, _ in pol.calls)))
    return f"{what}, calling {tools}" if tools else what


def _forced_hint(names: set[str], code: set[str] = frozenset()) -> str:  # type: ignore[assignment]
    """How to let the sweep end a forced turn: only ever for functions not known to have
    code, and worded as the trust decision it is (a declared name gets called)."""
    unknown = sorted(set(names) - set(code))
    known = sorted(set(code) & set(names))
    parts = []
    if unknown:
        one = len(unknown) == 1
        which = repr(unknown[0]) if one else "one of " + _and(_some([repr(n) for n in unknown]))
        parts.append(
            f"If {which} is an output schema with no code behind it (pydantic-ai's structured "
            "output calls one 'final_result'; LangChain's ToolStrategy names it after its "
            "schema), and only then, declare "
            + (f"it: output_tools={unknown!r}" if one else "just that name in output_tools=")
            + ". The sweep then calls it, with values from overrides=, so never declare a "
            "tool that runs code."
        )
    if known:
        parts.append(
            f"{_and(_some([repr(n) for n in known]))} "
            f"{'is a tool' if len(known) == 1 else 'are tools'} "
            "with code (a tools_from entry or a LangChain tool the sweep found), so the sweep "
            "never calls it as an output schema."
        )
    return " ".join(parts)


def _custom_tools_sentence(names: set[str]) -> str:
    custom = sorted(names)
    verb = "are OpenAI custom tools" if len(custom) != 1 else "is an OpenAI custom tool"
    return f"{_and(custom)} {verb}, which the sweep can't test yet."


def _no_tools_note(policy: _Policy) -> str:
    custom_note = f" {_custom_tools_sentence(policy.custom_tools)}" if policy.custom_tools else ""
    if policy.forced_names and not policy.structured:
        return (
            "no tools were bound to any model request the sweep answered, so no tool scenarios "
            "ran. The agent forced a call to "
            f"{_and(_some(sorted(policy.forced_names)))}, which no stub covers, so the sweep "
            "answered in text (it never calls a function whose real "
            "code could run), and the agent likely stopped there. "
            + _forced_hint(policy.forced_names, policy.forced_code)
            + custom_note
        )
    if policy.structured:
        # A router decided the turn: the sweep answered it with placeholder values, and
        # the route those picked may have no tools, or the app may have rejected them.
        routers = _and(sorted(policy.structured))
        return (
            f"no tools were bound to any model request, so no tool scenarios ran. The agent "
            f"first asked for structured output ({routers}); the sweep fills it with "
            "placeholder values (the first option of each choice), which may pick a route "
            "without tools or one the app rejects. Steer it to the route that uses tools "
            f"with overrides={{{sorted(policy.structured)[0]!r}: {{...}}}} (see Steering "
            "routers in the sweep guide)." + custom_note
        )
    if policy.custom_tools:
        names = sorted(policy.custom_tools)
        plural = len(names) != 1
        kind = "OpenAI custom tools were" if plural else "an OpenAI custom tool was"
        return (
            f"only {kind} bound ({_and(names)}), which the sweep can't test yet, "
            "so no tool scenarios ran."
        )
    fakes = sorted(n for n in policy.models if "fake" in n.lower())
    if fakes:
        return (
            f"no tools were bound to the model, so no tool scenarios ran. The agent's model "
            f"is {_and(fakes)}, a fake chat model; fakes often drop the tools in bind_tools(). "
            "Run the agent with its real provider model (for example ChatOpenAI with a dummy "
            "API key) instead: the sweep intercepts it, so it is never called."
        )
    return (
        "no tools were bound to any model request, so no tool scenarios ran. If the agent "
        "has tools, check that they reach the model through bind_tools() (a test double can "
        "drop them), or run it with its real provider model and a dummy API key."
    )


class _Stop(Exception):
    """Ends the sweep early (tool code escaped, or a run didn't finish: *run*)."""

    def __init__(self, run: _Run | None = None) -> None:
        super().__init__()
        self.run = run


def _fault_ran(report: SweepReport, run: _Run | None, tool: str) -> None:
    """Record that a fault scenario's fault ran on *tool* (whatever the verdict, and even if
    the run then didn't finish). A call alone doesn't show it: a one-time fault passes over
    the calls the app makes before it asks the model."""
    if run is None or report._faulted is None or tool in report._faulted:
        return
    if any(c.tool == tool and c.injected for c in run.first.calls):
        report._faulted.append(tool)


_NOT_ASKED = (
    "the model was never asked to act during this turn (a cached or canned reply, or "
    "only a router call?), so this scenario wasn't exercised"
)


def _not_asked(run: Any) -> str:
    """Why nothing was scripted: the model wasn't called, or it was but no request bound a
    tool the sweep could call (a binding not tied to its stub: see the normal-call rows)."""
    n = run.policy.first_requests
    if not n:
        return _NOT_ASKED
    return (
        f"the model was asked {_count(n, 'time')}, but no request bound a tool the sweep can "
        "call (see the tools' normal-call rows), so this scenario wasn't exercised"
    )


def _blank_but(reply: _reply.Reply) -> str:
    """The reply is empty, but the app wrote a message in another field: the sweep can't
    know whether the user is shown that one."""
    return (
        "the reply is empty in what the agent returned, which has a message in another field "
        f"({reply.message(_REDACTOR.value)[:80]!r}): check that the user sees it"
    )


def _when_asked(pol: _Policy, apply: Callable[[Any], Any]) -> Callable[[Any], None]:
    """*apply*'s rules, counting calls only from the model's first request for a tool. A
    fault that happens once would otherwise land on a call the app makes before it asks the
    model (a lookup, say), and the call the scenario is about would go through."""

    def rules(p: Any) -> None:
        before = len(p._rules)
        apply(p)
        for rule in p._rules[before:]:
            rule.decide = _from_first_request(pol, rule.decide)

    return rules


def _from_first_request(pol: _Policy, decide: Callable[[int], Any]) -> Callable[[int], Any]:
    own = 0  # the app's own calls so far; the probe decides under its lock

    def later(nth: int) -> Any:
        nonlocal own
        if not pol.requested_replies:
            own += 1
            return None
        return decide(nth - own)

    return later


def _calls_asked_for(run: _Run) -> list[Any]:
    """The first turn's calls since the model first asked for a tool: a lookup the app makes
    before that answers none of the model's calls."""
    replies = run.policy.reply_seq
    return [c for c in run.first.calls if replies and c.started_seq > replies[0]]
