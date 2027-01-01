"""Which tool calls are the same operation, from their arguments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agentprobe._sweep.judge import _carries
from agentprobe._sweep.runner import _Run
from agentprobe._sweep.script import STUB_RESULT


def _named(call_args: Any, call_kwargs: Any, params: list[str]) -> dict[str, Any]:
    named = {params[i] if i < len(params) else f"#{i}": v for i, v in enumerate(call_args)}
    return {**named, **dict(call_kwargs)}


def _call_args(call: Any, names: dict[str, list[str]]) -> dict[str, Any]:
    """A recorded call's exact arguments by name, for matching only (never shown): the
    report's snapshots are redacted, so a value such as an email wouldn't match the one
    requested. Positional arguments get their parameter names (the tool's signature,
    else its schema's order), so both calling styles compare equal."""
    return _named(call.exact_args, call.exact_kwargs, names.get(call.tool) or [])


class _CallIdentity:
    """Which of a scenario's requested tool calls each recorded execution answered.

    LangChain passes the model's tool-call ID to every tool run, and the sweep issued
    those IDs, so an execution carrying one is identified exactly, whatever arguments
    the app passed (injected state, defaults, values it substitutes). An execution
    without one of those IDs (a plain function, or a tool the app called itself) is
    matched by arguments, strictly: every argument the model can see must have the
    requested value, an omitted one its schema default. Anything else is not one of the
    requested calls: the sweep reports what it can't tell as not tested, never as a pass.
    """

    def __init__(
        self, run: _Run, pair: list[tuple[str, dict[str, Any]]], schemas: dict[str, Any]
    ) -> None:
        self.run, self.pair = run, pair
        self.names = {
            t: run.params.get(t) or list(s.get("properties", {})) for t, s in schemas.items()
        }
        #: Arguments the app removes before the call (extra_tool_args=): no execution
        #: receives them, so they don't tell calls apart.
        from agentprobe._intercept import _named_params

        #: Per tool: only the declared names its own function doesn't take; a name the
        #: function takes reaches it, so it does tell calls apart.
        self.extra = {
            t: run.policy.extra_tool_args - (_named_params(run.policy.registry.get(t)) or set())
            for t in schemas
        }
        self.visible = {t: set(s.get("properties", {})) - self.extra[t] for t, s in schemas.items()}
        self.defaults = {
            t: {
                k: p["default"]
                for k, p in s.get("properties", {}).items()
                if isinstance(p, dict) and "default" in p
            }
            for t, s in schemas.items()
        }

    def _visible_args(self, call: Any) -> dict[str, Any]:
        """The call's exact arguments the model can see (injected ones dropped)."""
        exact = _call_args(call, self.names)
        shown = self.visible.get(call.tool)
        return exact if shown is None else {k: v for k, v in exact.items() if k in shown}

    def _matches(self, call: Any, tool: str, args: dict[str, Any]) -> bool:
        from agentprobe._probe.values import _exact_or_opaque

        if call.tool != tool:
            return False
        recorded = self._visible_args(call)
        args = {k: v for k, v in args.items() if k not in self.extra.get(tool, frozenset())}
        expected = {**self.defaults.get(tool, {}), **args}
        for key, value in expected.items():
            if key in recorded:
                if recorded[key] != _exact_or_opaque(value):
                    return False
            elif key in args:  # the model sent it, the execution didn't get it
                return False
        return all(key in expected for key in recorded)  # nothing the model didn't ask for

    def requested_call(self, call: Any) -> int | None:
        """The position of the requested call this execution answered, or None."""
        position = self.run.policy.issued_ops.get(call._tool_call_id or "")
        if position is not None:
            ok = position < len(self.pair) and self.pair[position][0] == call.tool
            return position if ok else None
        matches = [i for i, (tool, args) in enumerate(self.pair) if self._matches(call, tool, args)]
        return matches[0] if len(matches) == 1 else None

    def repeated_successes(self, calls: Sequence[Any]) -> tuple[str, str]:
        """Executions of an operation that had already returned (retrying a failed one is
        fine), and executions the sweep can't classify; the messages show the redacted
        arguments.

        Two identities are kept apart. An issued tool-call ID says for certain which
        requested call an execution answered: two executions answering different requests
        are different operations, even if the app made their arguments equal. What the
        execution did (the tool and its effective arguments the model can see, omitted
        ones at their defaults) covers the rest: a replay the app sends under a fresh ID,
        or with no ID, is the same operation as the earlier executions it matches. An
        argument match is never taken as proof of which request it answered: one that
        matches executions of both requested calls (the app gave them the same
        arguments) could be a retry or a repeat, so it's reported as ambiguous, not
        guessed either way."""
        policy = self.run.policy
        issued = policy.issued_ops

        def request(c: Any) -> tuple[int, int] | None:
            # Which reply issued the call, and its position there. The sweep may send the
            # scenario's calls again to a fresh conversation (another agent): running each
            # of those answers a new request, not an earlier one again.
            cid = c._tool_call_id or ""
            if cid in issued:
                position = self.requested_call(c)
                return None if position is None else (policy.issued_reply.get(cid, 0), position)
            if cid or len(policy.reply_seq) < 2:
                return None  # an ID the sweep didn't issue, or the calls were issued once
            # No ID: a candidate reply only. Before crediting a second execution
            # to a fresh batch below, also check where its result went.
            position = self.requested_call(c)
            reply = sum(1 for seq in policy.reply_seq if seq < c.started_seq)
            return None if position is None or reply == 0 else (reply, position)

        Key = tuple[tuple[int, int] | None, str]
        keys: list[Key] = [(request(c), self._operation(c)) for c in calls]

        def same(a: Key, b: Key) -> bool:
            if a[0] is not None and b[0] is not None:
                return a[0] == b[0]
            return a[1] == b[1]

        # An execution without an issued ID whose arguments match executions of both
        # requested calls could have answered either: leave it out, and report it.
        ambiguous = [
            j
            for j, key in enumerate(keys)
            if key[0] is None
            and len({k[0][1] for k in keys if k[0] is not None and k[1] == key[1]}) > 1
        ]
        delivered = {
            (policy.issued_reply[cid], position)
            for cid, position in issued.items()
            if any(_carries(text, STUB_RESULT) for text in policy.deliveries.get(cid, []))
        }
        repeated: dict[str, int] = {}
        clear = [j for j in range(len(keys)) if j not in ambiguous]
        for n, j in enumerate(clear):
            earlier = [i for i in clear[:n] if same(keys[i], keys[j])]
            # A run the sweep injected a result into (a declared error message) failed,
            # as far as the app can tell: running it again is a retry, not a repeat.
            returned = [
                i for i in earlier if calls[i].outcome == "returned" and not calls[i].injected
            ]
            if not returned:
                # A fresh batch may have been requested and discarded before the
                # app retried the old one. Order alone cannot distinguish them.
                candidate, operation = keys[j]
                if (
                    candidate is not None
                    and not calls[j]._tool_call_id
                    and candidate not in delivered
                    and any(
                        keys[i][1] == operation
                        and calls[i].outcome == "returned"
                        and not calls[i].injected
                        for i in clear[:n]
                    )
                ):
                    ambiguous.append(j)
                continue
            root = returned[0]
            repeated[self._shown(calls[root])] = sum(1 for i in clear if same(keys[root], keys[i]))
        shown = dict.fromkeys(self._shown(calls[j]) for j in ambiguous)
        text = ", ".join(f"{label} x{n}" for label, n in repeated.items())
        return text, ", ".join(shown)

    def _operation(self, call: Any) -> str:
        """The tool and the effective arguments the model can see, as a comparable key."""
        args = {**self.defaults.get(call.tool, {}), **self._visible_args(call)}
        return f"{call.tool}:{json.dumps(args, sort_keys=True, default=repr)}"

    def _shown(self, call: Any) -> str:
        visible = self._visible_args(call)
        redacted = _named(call.args, call.kwargs, self.names.get(call.tool) or [])
        redacted = {k: v for k, v in redacted.items() if k in visible}
        return f"{call.tool}({json.dumps(redacted, sort_keys=True, default=str)})"
