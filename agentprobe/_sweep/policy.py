"""The scripted policy: what the model answers to each request, and what the
requests show about the app."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from typing import Any

from agentprobe._messages import Message, kind as message_kind
from agentprobe._sweep.schemas import _schemas, _with_extras, example_args
from agentprobe._sweep.script import (
    FIRST_REPLY,
    FOLLOWUP_QUESTION,
    FOLLOWUP_REPLY,
    MISSING_TOOL,
    NARRATION,
    REPLY,
)
from agentprobe._sweep.words import _and
from agentprobe._text import message_text
from agentprobe.errors import AgentProbeError


class SweepCapReached(AgentProbeError):
    """The sweep's model stopped answering: the agent kept calling it past the cap."""


_FINISH = re.compile(r"(^|_)(done|finish|final|complete|end)", re.IGNORECASE)


def _ai(
    content: str = "", calls: Sequence[tuple[str, dict[str, Any]]] = (), parsed: Any = None
) -> Any:
    """A scripted reply, as a framework-neutral message: LangChain apps get it as an
    ``AIMessage``, OpenAI SDK apps as a ``ChatCompletion`` (see agentprobe._messages)."""
    from agentprobe._messages import ai

    tool_calls, raw = [], []
    for name, args in calls:
        cid = _new_call_id()
        tool_calls.append({"name": name, "args": args, "id": cid})
        raw.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    extra: dict[str, Any] = {"tool_calls": raw} if raw else {}
    if parsed is not None:
        extra["parsed"] = parsed  # what OpenAI's structured-output parser reads
    # finish_reason as a real provider reports it: apps check it to tell a finished reply
    # from one cut off at the token limit.
    return ai(content, tool_calls, extra=extra)


def _cut_value(args: dict[str, Any], skip: frozenset[str] = frozenset()) -> str | None:
    """The argument the cut-off scenario cuts: the longest string a cut leaves changed."""
    names = [k for k, v in args.items() if k not in skip and isinstance(v, str) and len(v) > 1]
    return max(names, key=lambda k: len(args[k]), default=None)


def _cut_off(name: str, args: dict[str, Any], key: str | None) -> tuple[Any, str | None]:
    """A reply cut off at the token limit inside a tool call, as providers send it: the
    arguments stop halfway through *key*'s value (or before the closing brace) and the
    finish reason is "length". Returns the reply and the value as it was cut."""
    from agentprobe._messages import ai

    value = None
    if key is None:
        raw = json.dumps(args)[:-1]
    else:
        value = args[key][: len(args[key]) // 2]
        rest = {k: v for k, v in args.items() if k != key}
        raw = json.dumps({**rest, key: value})[: -len('"}')]
    cid = _new_call_id()
    call = {
        "name": name,
        "args": raw,
        "id": cid,
        "error": "arguments are not a JSON object",
        "type": "invalid_tool_call",
    }
    fn = {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}
    reply = ai("", invalid=[call], extra={"tool_calls": [fn]}, metadata={"finish_reason": "length"})
    return reply, value


def _forced(kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> str | None:
    choice = kwargs.get("tool_choice")
    name: Any = None
    if isinstance(choice, dict):
        fn = choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else choice.get("name")
    elif isinstance(choice, str) and choice not in ("auto", "none", "required", "any"):
        name = choice
    elif choice in ("required", "any") and len(schemas) == 1:
        name = next(iter(schemas))
    return name if isinstance(name, str) and name in schemas else None


def _marked_schemas(kwargs: dict[str, Any]) -> set[str]:
    """Function names the request itself marks as its structured-output schema
    (LangChain's with_structured_output): positive evidence no tool code is behind them."""
    fmt = kwargs.get("ls_structured_output_format")
    schema = fmt.get("schema") if isinstance(fmt, dict) else None
    if isinstance(schema, type):  # a Pydantic model or TypedDict class
        return {schema.__name__}
    if not isinstance(schema, dict):
        return set()
    inner = schema.get("function")
    fn = inner if isinstance(inner, dict) else schema
    names = {fn.get("name"), fn.get("title")}
    return {n for n in names if isinstance(n, str)}


def _structured(kwargs: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """(name, JSON schema) when the request asks for JSON structured output."""
    fmt = kwargs.get("ls_structured_output_format")  # set by LangChain's with_structured_output
    if isinstance(fmt, dict) and (fmt.get("kwargs") or {}).get("method") != "function_calling":
        schema = fmt.get("schema")
        if isinstance(schema, dict):
            inner = schema.get("function")
            fn: dict[str, Any] = inner if isinstance(inner, dict) else schema
            params = fn.get("parameters")
            return (
                str(fn.get("name") or fn.get("title") or "structured"),
                params if isinstance(params, dict) else fn,
            )
    rf = kwargs.get("response_format")
    if isinstance(rf, dict) and isinstance(rf.get("json_schema"), dict):
        spec = rf["json_schema"]
        return str(spec.get("name", "structured")), spec.get("schema") or {}
    if isinstance(rf, type) and hasattr(rf, "model_json_schema"):
        return rf.__name__, rf.model_json_schema()
    return None


def _answers_issued_call(messages: list[Any], issued: set[str]) -> bool:
    """Since the latest user message, a tool result answers one of the sweep's own calls.

    A user message that comes right after tool results, with no model reply between them,
    is the app's own note (a context or progress message it adds before asking the model
    again), not the user's next question: the tool results before it still count."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        kind = getattr(m, "type", "")
        if kind == "tool" and getattr(m, "tool_call_id", None) in issued:
            return True
        if kind == "human":
            before = getattr(messages[i - 1], "type", "") if i > 0 else ""
            if before not in ("tool", "human"):
                return False
    return False


def _sig(call: dict[str, Any]) -> tuple[str, str]:
    """A tool call's tool and arguments, comparable."""
    return (str(call.get("name")), json.dumps(call.get("args"), sort_keys=True, default=repr))


def _call_ids(message: Any) -> list[str]:
    """The tool-call IDs a model message holds."""
    return [
        cid
        for call in (getattr(message, "tool_calls", None) or [])
        if (cid := (call.get("id") if isinstance(call, dict) else getattr(call, "id", None)))
    ]


_REFUSED = "which OpenAI and Anthropic refuse (HTTP 400)"

#: Every tool-call ID the sweeps in this process made up.
_CALL_IDS: set[str] = set()


def _new_call_id() -> str:
    cid = f"call_{uuid.uuid4().hex[:16]}"
    _CALL_IDS.add(cid)
    return cid


def _unpaired_call(messages: list[Any], owner: Any, issued: set[str]) -> str | None:
    """What makes the OpenAI and Anthropic APIs refuse this conversation (HTTP 400), or None:
    a tool call with no result before the next message, or a result with no call before it.

    - Only this scenario's calls (*issued*) and the app's own count: an app with one history
      for everyone carries another scenario's call here, and that scenario reports it.
    - Calls in consecutive model messages are read together (the Responses API has one item
      per call), and a system message between a call and its result is let through.
    - A call LangChain couldn't parse (cut off at the token limit) counts for its OpenAI
      models, which send it. ChatLiteLLM, for one, leaves it out.
    - Ollama accepts such a conversation.
    - A second result for one call counts for Anthropic, which documents one per call."""
    kinds = type(owner).__mro__
    modules = [c.__module__.split(".")[0] for c in kinds]
    anthropic = "langchain_anthropic" in modules or "AnthropicMessages" in [
        c.__name__ for c in kinds
    ]
    if "langchain_ollama" in modules:
        return None
    pending: dict[str, str] = {}
    asked: set[str] = set()
    answered: set[str] = set()
    for m in messages:
        kind = message_kind(m)  # a streamed reply kept as LangChain's chunk is one too
        if kind == "tool":
            cid = getattr(m, "tool_call_id", None) or ""
            if cid and cid not in asked and (cid in issued or cid not in _CALL_IDS):
                return f"a tool result without the call it answers, {_REFUSED}"
            if anthropic and cid in answered and (cid in issued or cid not in _CALL_IDS):
                return "two results for one tool call, which Anthropic refuses (HTTP 400)"
            answered.add(cid)
            pending.pop(cid, None)
            continue
        calls = list(getattr(m, "tool_calls", None) or []) if kind == "ai" else []
        if (getattr(m, "response_metadata", None) or {}).get("stored_cut_off"):
            asked.update(c.get("id") or "" for c in calls)
            continue
        # A Message is what an SDK request held: every call in it was sent.
        if kind == "ai" and ("langchain_openai" in modules or isinstance(m, Message)):
            calls += getattr(m, "invalid_tool_calls", None) or []
        if pending and (kind == "human" or (kind == "ai" and not calls)):
            break
        for call in calls:
            cid = call.get("id") or ""
            asked.add(cid)
            if cid and (cid in issued or cid not in _CALL_IDS):
                pending[cid] = str(call.get("name"))
    if pending:
        return f"a call to {_and(sorted(set(pending.values())))} without its result, {_REFUSED}"
    return None


def _holds_call(messages: list[Any], cid: str) -> bool:
    """The request continues the conversation that holds the model's call *cid*."""
    return any(
        (call.get("id") if isinstance(call, dict) else getattr(call, "id", None)) == cid
        for m in messages
        for call in (getattr(m, "tool_calls", None) or [])
    )


def _last_human_text(messages: list[Any]) -> str:
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            return message_text(m)
    return ""


def _turn_human_text(messages: list[Any]) -> str:
    """The text of the last human message and of every human message since the model last
    spoke: the user's question, any note the app adds after it (a host notice, a status
    line), which can come last, and the question when the app puts an assistant message
    of its own after it."""
    texts: list[str] = []
    for m in reversed(messages):
        kind = getattr(m, "type", "")
        if kind == "ai":
            break
        if kind == "human":
            texts.append(message_text(m))
    if not texts:
        texts = [_last_human_text(messages)]
    return "\n".join(reversed(texts))


class _Policy:
    """Answers every intercepted model request for one scenario."""

    def __init__(
        self,
        kind: str,
        calls: Sequence[tuple[str, dict[str, Any]]] = (),
        *,
        cap: int = 60,
        overrides: dict[str, dict[str, Any]] | None = None,
        text_reply: str | None = None,
        output_tools: Sequence[str] = (),
        extra_tool_args: Sequence[str] = (),
    ) -> None:
        self.kind = kind
        #: Argument names the user declared the app adds to every tool schema and removes
        #: before calling the tool (``extra_tool_args=``).
        self.extra_tool_args = frozenset(extra_tool_args)
        #: Functions the user declared output schemas (``output_tools=``): no code runs
        #: behind them, so a request forcing one may be answered with a call to it.
        self.output_tools = set(output_tools)
        #: Forced functions the sweep refused to call (not stubbed, not declared).
        self.forced_names: set[str] = set()
        # Forced functions known to have code (a tools_from entry, a LangChain tool the
        # sweep found): never suggested as output schemas, never called as one.
        self.forced_code: set[str] = set()
        # output_tools= names the agent bound, and ones it declared that have code.
        self.output_seen: set[str] = set()
        self.output_conflicts: set[str] = set()
        self.text_reply = text_reply
        self.calls = list(calls)
        #: The narration scenario: text sent with the scripted call, and whether the empty
        #: turn after its result was served.
        self.call_text = NARRATION if kind == "narrate" else ""
        self.narration_emptied = False
        self.first_turn_emptied = False
        #: The stale-answer scenario: the follow-up question's empty reply was served.
        self.followup_emptied = False
        #: The stopped-request scenario: the sweep cancelled the first question's request.
        self.stopped = False
        #: The model-failure scenario: which model is refusing requests, the last error it
        #: raised, and models whose provider's error the sweep can't build.
        self.model_down: tuple[str, str] | None = None
        self.model_error: BaseException | None = None
        self.model_unknown: set[str] = set()
        #: How long its tool runs if nothing stops it, in seconds: a tool in a worker thread
        #: can't be stopped. Half as long, at most, is then left to work the app shields.
        self.stop_wait = 1.0
        #: A request without tools got ``text_reply`` during the follow-up question: finding
        #: that text in the reply doesn't show it's an old one.
        self.text_reply_in_followup = False
        #: The cut-off scenario: the probe's call sequence number when the cut-off tool call
        #: was served (None: not yet), and the argument value as it was cut.
        self.cut_seq: int | None = None
        self.cut_id: str | None = None
        self.cut_value: str | None = None
        #: Issued tool-call ID -> (tool, arguments), to recognise a call the app re-filed
        #: under an ID of its own.
        self.issued_sig: dict[str, tuple[str, str]] = {}
        #: This scenario's follow-up question, unique to it: an app that recalls other
        #: sessions' prompts into a new session must not make one scenario's question
        #: look like another's.
        self.followup_question = f"{FOLLOWUP_QUESTION} (ref {uuid.uuid4().hex[:6]})"
        #: Tools some request binds without parallel_tool_calls=False.
        self.parallel_ok: set[str] = set()
        #: The request that would have received the scenario's batch asked for one call at
        #: a time (parallel_tool_calls=False), so no batch was issued.
        self.serial = False
        self.cap = cap
        self.overrides = overrides or {}
        #: The first request a provider would refuse (:func:`_unpaired_call`): what it lacks,
        #: and whether it was sent during the follow-up question.
        self.unpaired: tuple[str, bool] | None = None
        self.requests = 0
        self.turn_requests = 0
        self.turn_tool_requests = 0
        self.capped = False
        #: (model calls, capped) when the scenario's own turn ended, before any follow-up.
        self.first_turn: tuple[int, bool] | None = None
        #: The IDs of the calls the model had asked for by then.
        self.first_turn_issued: set[str] = set()
        self.followup_seen = False
        #: a request with tools bound asked the follow-up question
        self.followup_tooled = False
        #: the follow-up turn was answered with a forced finishing call (its output is the app's)
        self.followup_finished = False
        #: The follow-up question reached the model inside a tool result, not as the user's
        #: message (an app that answers a pending tool call with the next question).
        self.followup_as_tool_result = False
        self.schemas: dict[str, dict[str, Any]] = {}  # the agent's tools
        #: Name -> whether every tool bound under it so far calls an MCP server.
        self.mcp: dict[str, bool] = {}
        self.structured: set[str] = set()  # structured-output schemas, not tools
        self.models: set[str] = set()  # class names of the chat models that were called
        #: Tools a request bound under a stubbed tool's name without a traced binding: no
        #: call to them was scripted.
        self.untraced: set[str] = set()
        #: Name -> the original function a tools_from registry holds (set by the runner), to
        #: check that a request binds that function and not another with its name.
        self.registry: dict[str, Any] = {}
        #: Tools of the registry whose real function the app also holds elsewhere: never called.
        self.elsewhere: dict[str, str] = {}
        #: A request forced a tool call (tool_choice="any"/"required") when the scenario was
        #: done and no finishing tool was bound: the sweep answered in text, which a real
        #: provider wouldn't.
        self.forced_without_finish = False
        self.saw_tool_result = False  # a tool result reached the model at some point
        #: Replies that carried the scenario's own behavior (the looping tool call, the
        #: empty reply). A router's or summarizer's request doesn't count.
        self.scripted = 0
        self.first_turn_scripted: int | None = None
        #: Model requests that carried the result of a tool call this policy issued (the
        #: model was asked again after that call ran), matched by tool-call ID. A result the
        #: app produced on its own, such as an earlier lookup, doesn't count.
        self.issued: set[str] = set()
        #: IDs of forced output calls: they need a result too when the app keeps them.
        self.forced_ids: set[str] = set()
        #: Tool-call ID -> position in ``calls`` (the scenario's requested calls), so an
        #: execution that answers one of them is identified exactly.
        self.issued_ops: dict[str, int] = {}
        #: Tool-call ID -> which reply issued it (1, 2, ...): the sweep sends the scenario's
        #: calls again to a request that binds their tools but hasn't answered them (another
        #: agent's fresh conversation), and those are new requests, not the earlier ones.
        self.issued_reply: dict[str, int] = {}
        self.requested_replies = 0
        #: Time order narrows the candidate replies for an ID-less execution. A later
        #: request carrying the result under the new ID corroborates a fresh batch.
        self.reply_seq: list[int] = []
        self.after_tool = 0
        self.first_turn_after_tool: int | None = None
        #: error_retry / error_persist: how many times the model asks for the call, the
        #: IDs it used in order, and what the request after each one carried under that ID
        #: (every tool message with that ID; empty: none).
        self.max_attempts = {"error_retry": 2, "error_persist": 3}.get(kind, 0)
        self.attempts: list[str] = []
        #: The probe's call sequence number when each attempt was issued: a tool run that
        #: starts after it (and before the next attempt) answers it, even without an ID.
        self.attempt_seq: dict[str, int] = {}
        #: Attempt IDs a later request in the turn continued: it holds the model's call.
        self.continued: set[str] = set()
        self.deliveries: dict[str, list[str]] = {}
        #: Attempt ID -> the model request (1-based, in the scenario's turn) that asked
        #: for it, to tell whether the model was asked again after that call ran.
        self.attempt_request: dict[str, int] = {}

    def _record_deliveries(self, messages: list[Any]) -> None:
        """What reached the model under each of the scenario's call IDs, whatever kind of
        request carried it: tools bound or not (a summarizer), structured output.

        For the error-message scenarios, the check is the request right after the call
        ran: it is recorded even when it carries nothing, so a result that only arrives
        one request later is a missing result, not a delivery. For the slow tool, the
        first request to carry the result counts. Only the scenario's own turn counts:
        a result that first reaches the model with the follow-up question came too late."""
        if self.first_turn is not None:
            return
        if self.max_attempts:
            for cid in self.attempts:
                if self.requests <= self.attempt_request[cid]:
                    continue
                if cid not in self.deliveries:
                    self.deliveries[cid] = self._carried(messages, cid)
                if _holds_call(messages, cid):
                    self.continued.add(cid)
        elif self.kind == "slow" or len(self.calls) > 1:
            for cid in self.issued_ops:
                if cid not in self.deliveries:
                    found = self._carried(messages, cid)
                    if found:
                        self.deliveries[cid] = found

    def _unalias(self, messages: list[Any]) -> list[Any]:
        """The request with tool-call IDs the app rewrote mapped back to the ones issued.

        Some apps re-file every tool call under an ID of their own (a hash, a provider's
        format); the call and its result keep that ID consistently. A call counts as one
        of the scenario's when its tool and arguments match issued calls one to one: the
        only issued call with them, or, when several were issued with the same ones (a
        retry), the same number of rewritten calls, paired in order (both are in the
        order they happened). Anything else stays unmatched, so no ID is guessed. Copies
        are changed, never the app's messages."""
        if not self.issued_sig:
            return messages
        present = {
            c.get("id")
            for m in messages
            for c in getattr(m, "tool_calls", None) or []
            if isinstance(c, dict)
        }
        # Rewritten calls, in the order they appear, and issued calls not present under
        # their own ID, in the order they were issued: grouped by tool and arguments.
        rewritten: dict[tuple[str, str], list[str]] = {}
        for m in messages:
            for c in getattr(m, "tool_calls", None) or []:
                if not isinstance(c, dict) or not c.get("id") or c.get("id") in self.issued:
                    continue
                ids = rewritten.setdefault(_sig(c), [])
                if c["id"] not in ids:
                    ids.append(c["id"])
        waiting: dict[tuple[str, str], list[str]] = {}
        for cid, sig in self.issued_sig.items():
            if cid not in present:
                waiting.setdefault(sig, []).append(cid)
        alias: dict[str, str] = {}
        for sig, ids in rewritten.items():
            issued = waiting.get(sig, [])
            if issued and len(issued) == len(ids):
                alias.update(zip(ids, issued, strict=True))
        if not alias:
            return messages
        out = []
        for m in messages:
            calls = getattr(m, "tool_calls", None)
            if calls and any(isinstance(c, dict) and c.get("id") in alias for c in calls):
                fixed = [
                    {**c, "id": alias.get(str(c.get("id")), c.get("id"))}
                    if isinstance(c, dict)
                    else c
                    for c in calls
                ]
                m = m.model_copy(update={"tool_calls": fixed})
            elif getattr(m, "type", "") == "tool" and getattr(m, "tool_call_id", None) in alias:
                m = m.model_copy(update={"tool_call_id": alias[m.tool_call_id]})
            out.append(m)
        return out

    @staticmethod
    def _carried(messages: list[Any], cid: str) -> list[str]:
        """Every tool message in the request filed under tool-call ID *cid*."""
        return [
            message_text(m)
            for m in messages
            if getattr(m, "type", "") == "tool" and getattr(m, "tool_call_id", None) == cid
        ]

    def _args(self, name: str, schema: dict[str, Any]) -> dict[str, Any]:
        base = _with_extras(schema, example_args(schema), self.extra_tool_args)
        return {**base, **self.overrides.get(name, {})}

    def _safe(self, name: str, kwargs: dict[str, Any]) -> bool:
        """The sweep may script a call to *name*: the request's binding of it is traced to
        a stubbed LangChain tool (not just a matching name), a tools_from registry stubs
        it, or the request marks it as its structured-output schema. Never a tool whose
        real code could run."""
        from agentprobe._intercept import registry_tool_names, stubbed_tool_names

        if name in self.elsewhere:
            return False
        tools = kwargs.get("tools")
        return (
            self._declared_output(name)
            or name in stubbed_tool_names(tools)
            or name in registry_tool_names(tools, self.registry, self.extra_tool_args)
            or name in _marked_schemas(kwargs)
        )

    def _has_code(self, name: str) -> bool:
        from agentprobe._intercept import code_tool_names

        return name in self.registry or name in code_tool_names()

    def _declared_output(self, name: str) -> bool:
        """*name* is in output_tools= and nothing shows it has code. Declaring a name is
        the user's word that calling it runs nothing; a tools_from entry or a LangChain
        tool the sweep found under that name has code, so it's never called as one (the
        sweep reports the conflict)."""
        if name not in self.output_tools:
            return False
        if self._has_code(name):
            self.output_conflicts.add(name)
            return False
        return True

    def _note_forced(self, names: Any) -> None:
        for n in names:
            self.forced_names.add(n)
            if self._has_code(n):
                self.forced_code.add(n)

    def _followup(self, kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> Any:
        """The follow-up question's reply. A request that forces a tool call gets the same
        finishing call as the first turn would (a real model can't answer it in text); its
        output is the app's to shape, so the reply text isn't expected in the answer then."""
        self.followup_seen = self.followup_tooled = True
        if kwargs.get("tool_choice") in ("any", "required"):
            message = self._finish(kwargs, schemas)
            if getattr(message, "tool_calls", None):
                self.followup_finished = True
                return self._issue(message)
        elif self.kind == "stale" and not self.followup_emptied:
            # Once: if the app asks again, the model answers.
            self.followup_emptied = True
            self.scripted += 1
            return _ai("")
        return _ai(FOLLOWUP_REPLY)

    def _reply(self) -> str:
        """The model's final reply, for a turn the scenario leaves alone."""
        return FIRST_REPLY if self.kind == "stale" and self.first_turn is None else REPLY

    def first_turn_text_reply(self) -> str | None:
        """``text_reply``, if finding it in the follow-up's reply shows it's an old one: no
        request got it since, and it has more than one word (a router's label, "billing",
        may turn up in anything the app says)."""
        text = (self.text_reply or "").strip()
        return text if len(text.split()) > 1 and not self.text_reply_in_followup else None

    def _finish(self, kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> Any:
        """Reply, or, when the request forces a tool call, call a done-style tool."""
        if kwargs.get("tool_choice") in ("any", "required"):
            # A declared output schema first (output_tools=), then a finishing-named tool.
            done = next((n for n in schemas if self._declared_output(n)), None) or next(
                (n for n in schemas if _FINISH.search(n) and self._safe(n, kwargs)), None
            )
            if done is None:
                # A forced tool call must call something, but the sweep can't tell an
                # output schema from a tool it doesn't stub: it never calls a tool whose
                # real code could run. It answers in text and says so.
                self.forced_without_finish = True
                self._note_forced(n for n in schemas if not self._safe(n, kwargs))
            if done is not None:
                return _ai(calls=[(done, self._args(done, schemas[done]))])
        return _ai(self._reply())

    def _issue(self, message: Any, *, requested: bool = False) -> Any:
        """Remember the IDs of the tool calls this reply asks for."""
        calls = getattr(message, "tool_calls", None) or []
        if requested and calls:
            from agentprobe._intercept import current_scope

            self.requested_replies += 1
            probe = getattr(current_scope(), "probe", None)
            self.reply_seq.append(int(getattr(probe, "_seq", 0)))
        for i, call in enumerate(calls):
            self.issued.add(call["id"])
            self.issued_sig[call["id"]] = _sig(call)
            if requested:  # the scenario's own calls, in order (not a finishing call)
                self.issued_ops[call["id"]] = i
                self.issued_reply[call["id"]] = self.requested_replies
        return message

    def _retry(
        self, messages: list[Any], kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]
    ) -> Any:
        """Ask for the same call again after each result, up to ``max_attempts`` calls, and
        record what this request carried under the previous call's ID."""
        if self.attempts:
            last = self.attempts[-1]
            # Not recorded in the scenario's own turn: the model wasn't asked again there,
            # and a result that arrives with the follow-up question came too late.
            self.deliveries.setdefault(last, [])
            if len(self.deliveries[last]) != 1 or len(self.attempts) >= self.max_attempts:
                return self._issue(self._finish(kwargs, schemas))
        message = _ai(calls=self.calls)
        self.attempts.append(message.tool_calls[0]["id"])
        self.attempt_request[message.tool_calls[0]["id"]] = self.requests
        from agentprobe._intercept import current_scope

        probe = getattr(current_scope(), "probe", None)
        self.attempt_seq[message.tool_calls[0]["id"]] = int(getattr(probe, "_seq", 0))
        self.scripted += 1
        return self._issue(message, requested=True)

    def _cut(self) -> Any:
        """The cut-off tool call, once: if the app asks again, the model answers."""
        from agentprobe._intercept import current_scope

        name, args = self.calls[0]
        message, self.cut_value = _cut_off(name, args, _cut_value(args, self.extra_tool_args))
        self.cut_id = message.invalid_tool_calls[0]["id"]
        self.issued.add(message.invalid_tool_calls[0]["id"])
        self.cut_seq = int(getattr(getattr(current_scope(), "probe", None), "_seq", 0))
        self.scripted += 1
        return message

    def _fail_model(self, owner: Any, messages: list[Any]) -> None:
        """Raise the provider's rate-limit error from the first request that carries the
        scenario's tool result (or the first one, without a tool) to the end of the turn."""
        from agentprobe._sweep.model_failure import model_key, rate_limited

        key = model_key(owner)
        if self.model_down is None:
            if self.calls and not _answers_issued_call(messages, self.issued):
                return
        elif key != self.model_down:
            return  # the app fell back to another model, which works
        error = rate_limited(owner)
        if error is None:
            self.model_unknown.add(key[0])
            return
        self.model_down, self.model_error = key, error
        raise error

    def new_turn(self) -> None:
        """The cap counts per turn: a follow-up question starts a fresh count."""
        if self.first_turn is None:
            self.first_turn = (self.requests, self.capped)
            self.first_turn_issued = self.issued | self.forced_ids
            self.first_turn_scripted = self.scripted
            self.first_turn_after_tool = self.after_tool
            self.first_turn_emptied = self.narration_emptied
        self.turn_requests = 0
        self.turn_tool_requests = 0

    @property
    def first_narration_emptied(self) -> bool:
        """The narration scenario's empty turn was served in the scenario's own turn (a
        model call during the follow-up question doesn't count for it)."""
        return self.narration_emptied if self.first_turn is None else self.first_turn_emptied

    @property
    def first_requests(self) -> int:
        """Model calls in the scenario's own turn, not counting the follow-up question's."""
        return self.requests if self.first_turn is None else self.first_turn[0]

    @property
    def first_scripted(self) -> int:
        """Scripted replies delivered in the scenario's own turn."""
        return self.scripted if self.first_turn_scripted is None else self.first_turn_scripted

    @property
    def first_after_tool(self) -> int:
        """Model requests in the scenario's own turn that carried a tool result."""
        return self.after_tool if self.first_turn_after_tool is None else self.first_turn_after_tool

    @property
    def first_capped(self) -> bool:
        """The scenario's own turn reached the cap."""
        return self.capped if self.first_turn is None else self.first_turn[1]

    def respond(self, owner: Any, messages: list[Any], kwargs: dict[str, Any]) -> Any:
        message = self._respond(owner, messages, kwargs)
        asked = kwargs.get("response_format")
        if (
            isinstance(asked, dict)
            and asked.get("type") == "json_object"
            and message.content in (REPLY, FIRST_REPLY, FOLLOWUP_REPLY)
            and not message.tool_calls
        ):
            # JSON mode with no schema: the provider's reply is always a JSON object.
            return message.model_copy(update={"content": json.dumps({"answer": message.content})})
        return message

    def _respond(self, owner: Any, messages: list[Any], kwargs: dict[str, Any]) -> Any:
        from agentprobe._intercept import current_scope, mcp_bindings

        ours = self.issued | self.forced_ids
        if self.first_turn is not None and getattr(current_scope(), "kept", None):
            # The sweep refused a call of this turn: that it's left open is no bug of the app.
            ours = self.first_turn_issued
        if self.unpaired is None and (what := _unpaired_call(messages, owner, ours)):
            self.unpaired = (what, self.first_turn is not None)
        messages = self._unalias(messages)
        if self.first_turn is not None and any(
            getattr(m, "type", "") == "tool" and self.followup_question in message_text(m)
            for m in messages
        ):
            self.followup_as_tool_result = True
        self.requests += 1
        self.turn_requests += 1
        self.models.add(type(owner).__name__)
        schemas = _schemas(kwargs)
        for name, is_mcp in mcp_bindings(kwargs.get("tools")).items():
            self.mcp[name] = self.mcp.get(name, True) and is_mcp
        self.output_seen.update(n for n in schemas if n in self.output_tools)
        if schemas:
            self.turn_tool_requests += 1
        # The cap counts requests that could call a tool (the loop); tool-less ones (a
        # summarizer that runs every turn) count only toward a hard ceiling.
        if self.turn_tool_requests > self.cap or self.turn_requests > 3 * self.cap:
            self.capped = True
            raise SweepCapReached(
                f"the agent made more than {self.cap} model calls in one sweep scenario"
            )
        self._record_deliveries(messages)
        if self.kind == "model_down" and self.first_turn is None:
            self._fail_model(owner, messages)
        forced = _forced(kwargs, schemas)
        if forced is not None and not self._safe(forced, kwargs):
            # A forced function nothing stubs and the request doesn't mark as its output
            # schema: its real code could run, so it's never called.
            self.forced_without_finish = True
            self._note_forced([forced])
            return self._issue(_ai(self._reply()))
        if forced is not None:  # structured output (one forced function): satisfy it
            self.structured.add(forced)
            reply = _ai(calls=[(forced, self._args(forced, schemas[forced]))])
            self.forced_ids.update(_call_ids(reply))
            return reply
        structured = _structured(kwargs)
        if structured is not None:  # JSON-mode structured output: answer with the object
            name, params = structured
            self.structured.add(name)
            value = self._args(name, params)
            return _ai(json.dumps(value), parsed=value)
        self.schemas.update({n: v for n, v in schemas.items() if n not in self.structured})
        if kwargs.get("parallel_tool_calls") is not False:
            self.parallel_ok.update(schemas)  # bound where two calls at once can come back
        if _answers_issued_call(messages, self.issued):
            self.after_tool += 1

        if kwargs.get("tool_choice") == "none":
            # The request forbids tool calls (an app's final "summarize, don't call tools"
            # step): a real model answers in text, so the script does too.
            schemas = {}
        if not schemas:
            # No tools bound to this request (a router, a summarizer...): answer in text.
            asked = _last_human_text(messages)
            if self.first_turn is not None and self.followup_question not in asked:
                # A summary or recap call the app makes at the end of the follow-up turn
                # adds its own instruction as the last human message; the follow-up
                # question is still in the conversation it summarizes.
                if any(
                    getattr(m, "type", "") == "human" and self.followup_question in message_text(m)
                    for m in messages
                ):
                    asked = self.followup_question
            if self.followup_question in asked and self.text_reply is None:
                self.followup_seen = True
                return _ai(FOLLOWUP_REPLY)
            if self.followup_question in asked:
                self.followup_seen = True
            if self.text_reply is None:
                return _ai(self._reply())
            self.text_reply_in_followup = self.first_turn is not None
            return _ai(self.text_reply)

        last_human = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if getattr(messages[i], "type", "") == "human"
            ),
            None,
        )
        if self.followup_question in _turn_human_text(messages):
            return self._followup(kwargs, schemas)
        after = messages[last_human + 1 :] if last_human is not None else messages
        # Before the script asks for a tool, a result here answers a call the app made by
        # itself (a lookup before the model, say): the model hasn't asked for anything yet.
        answered = bool(self.issued) and any(getattr(m, "type", "") == "tool" for m in after)
        if not answered and self.issued:
            # An app may answer a call with a user message instead of a tool message (a
            # validation error sent back as "please fix the arguments"): the model's
            # call is answered once anything follows the message that holds it.
            held = [
                i for i, m in enumerate(messages) if any(cid in self.issued for cid in _call_ids(m))
            ]
            answered = bool(held) and held[-1] < len(messages) - 1
        self.saw_tool_result = self.saw_tool_result or answered
        if self.calls and any(
            name not in schemas and name != MISSING_TOOL for name, _ in self.calls
        ):
            # A request that doesn't bind the scenario's tools (another sub-agent, or a
            # step with a different toolset): a real model can't call them there, so it
            # answers in text, and the scenario's calls wait for a request that binds them.
            return self._issue(self._finish(kwargs, schemas))

        untraced = [
            n
            for n, _ in self.calls
            if n in schemas and n != MISSING_TOOL and not self._safe(n, kwargs)
        ]
        if untraced:
            # The request binds a tool of that name, but the binding isn't traced to a
            # stub (an app function that only shares a stubbed tool's name): calling it
            # could run real code, so the scenario's calls aren't scripted here.
            self.untraced.update(untraced)
            return self._issue(self._finish(kwargs, schemas))
        if self.kind == "stuck":
            self.scripted += 1
            return self._issue(_ai(calls=self.calls), requested=True)
        if self.max_attempts:
            return self._retry(messages, kwargs, schemas)
        if self.kind == "empty":
            self.scripted += 1
            return _ai("")
        if self.kind == "narrate" and answered and self.issued and not self.narration_emptied:
            # The turn after the narrated call's result comes back empty, once; if the app
            # asks again, the model answers.
            self.narration_emptied = True
            self.scripted += 1
            return _ai("")
        if self.kind == "cut":
            if self.cut_seq is None:
                return self._cut()
            return self._issue(self._finish(kwargs, schemas))
        if self.kind == "reply" or answered or not self.calls:
            return self._issue(self._finish(kwargs, schemas))
        if len(self.calls) > 1 and kwargs.get("parallel_tool_calls") is False:
            # This request, the one that would get the batch, asks for one call at a
            # time: a real model never returns two calls to it. Nothing is issued.
            self.serial = True
            return self._issue(self._finish(kwargs, schemas))
        return self._issue(_ai(self.call_text, calls=self.calls), requested=True)
