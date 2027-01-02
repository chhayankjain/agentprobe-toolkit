"""LangChain front end for :class:`agentprobe.scripted_model.ScriptedModel`.

Get it with ``model.langchain()``. Needs ``langchain-core`` (the ``[langchain]``
extra). Streams each scripted reply as a single chunk.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field

from agentprobe._messages import from_served, normalize, to_langchain, tool_names
from agentprobe.scripted_model import ScriptedModel, Served


def _normalize(m: BaseMessage) -> dict[str, Any]:
    return normalize(m)


def _tool_names(tools: Any) -> list[str]:
    return tool_names(tools)


def _ai_message(served: Served) -> AIMessage:
    message = to_langchain(from_served(served))
    assert isinstance(message, AIMessage)
    return message


def _chat_result(message: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=message)])


def _generation_chunk(message: AIMessage) -> ChatGenerationChunk:
    from langchain_core.messages import AIMessageChunk
    from langchain_core.messages.tool import tool_call_chunk

    from agentprobe._intercept import _chunk

    raw_calls = message.additional_kwargs.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        chunks = [
            tool_call_chunk(
                name=tc["function"].get("name"),
                args=tc["function"].get("arguments"),
                id=tc.get("id"),
                index=i,
            )
            for i, tc in enumerate(raw_calls)
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
        ]
        metadata = dict(message.response_metadata)
        metadata.setdefault("finish_reason", "tool_calls")
        chunk = AIMessageChunk(
            content=message.content,
            tool_call_chunks=chunks,
            additional_kwargs=copy.deepcopy(message.additional_kwargs),
            response_metadata=metadata,
        )
    else:
        chunk = _chunk(message)
        if message.additional_kwargs:
            chunk.additional_kwargs = copy.deepcopy(message.additional_kwargs)
    return ChatGenerationChunk(message=chunk)


class ScriptedChatModel(BaseChatModel):
    """A LangChain chat model that follows a script. Every request is recorded on
    the script; rejected requests raise a ``ModelCallRejected`` subclass."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: ScriptedModel = Field(exclude=True)

    @property
    def _llm_type(self) -> str:
        return "agentprobe-scripted"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        # tool_choice is accepted for compatibility and ignored: the script, not
        # the request, decides whether the model calls a tool (documented).
        formatted = [convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=formatted, **kwargs)

    def _serve(
        self,
        messages: list[BaseMessage],
        kwargs: dict[str, Any],
        abandoned: threading.Event | None = None,
    ) -> ChatResult:
        result, returned = self._serve_parts(messages, kwargs, abandoned, _chat_result)
        returned()
        chat_result: ChatResult = result
        return chat_result

    def _serve_parts(
        self,
        messages: list[BaseMessage],
        kwargs: dict[str, Any],
        abandoned: threading.Event | None,
        build: Callable[[AIMessage], Any],
    ) -> tuple[Any, Callable[[], None]]:
        """The reply built by *build*, and the function that records it as returned: run
        just before the reply reaches the caller. A reply whose build fails was never
        returned."""
        normalized = [_normalize(m) for m in messages]
        if not normalized:
            raise self._unsupported(messages, kwargs, "the request has no messages")
        record, served = self.script._begin(
            normalized, _tool_names(kwargs.get("tools")), "langchain", abandoned=abandoned
        )
        try:
            if served.exception is not None:
                raise served.exception
            built = build(_ai_message(served))
            return built, functools.partial(self.script._handed_back, record)
        finally:
            self.script._end()

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Any:
        """Reject this path for fault scripts; preserve LangChain's default otherwise."""
        if self.script.has_fault_steps:
            raise self._unsupported(
                [],
                kwargs,
                "with_structured_output() is not supported with provider fault steps",
            )
        return super().with_structured_output(schema, include_raw=include_raw, **kwargs)

    def batch(
        self,
        inputs: list[Any],
        config: Any = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Any]:
        """Reject batching only when provider faults could be hidden by inherited calls."""
        if self.script.has_fault_steps:
            raise self._unsupported(
                [], kwargs, "batch() is not supported with provider fault steps"
            )
        return super().batch(inputs, config=config, return_exceptions=return_exceptions, **kwargs)

    async def abatch(
        self,
        inputs: list[Any],
        config: Any = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Any]:
        """Reject async batching only when provider faults could be hidden."""
        if self.script.has_fault_steps:
            raise self._unsupported(
                [], kwargs, "abatch() is not supported with provider fault steps"
            )
        return await super().abatch(
            inputs, config=config, return_exceptions=return_exceptions, **kwargs
        )

    def batch_as_completed(  # type: ignore[override]  # Runnable overloads do not match the scripted model's broad output type.
        self,
        inputs: Sequence[Any],
        config: Any = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> Iterator[tuple[int, Any | Exception]]:
        """Reject completion-order batching when provider faults are scripted."""
        if self.script.has_fault_steps:
            raise self._unsupported(
                [], kwargs, "batch_as_completed() is not supported with provider fault steps"
            )
        yield from super().batch_as_completed(  # type: ignore[call-overload]
            inputs, config=config, return_exceptions=return_exceptions, **kwargs
        )

    async def abatch_as_completed(  # type: ignore[override]  # Runnable overloads do not match the scripted model's broad output type.
        self,
        inputs: Sequence[Any],
        config: Any = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[tuple[int, Any | Exception]]:
        """Reject async completion-order batching when provider faults are scripted."""
        if self.script.has_fault_steps:
            raise self._unsupported(
                [], kwargs, "abatch_as_completed() is not supported with provider fault steps"
            )
        async for item in super().abatch_as_completed(  # type: ignore[call-overload]
            inputs, config=config, return_exceptions=return_exceptions, **kwargs
        ):
            yield item

    def _unsupported(
        self, messages: list[BaseMessage], kwargs: dict[str, Any], detail: str
    ) -> Exception:
        """Record an unsupported operation (it fails the gate) and return the
        exception to raise."""
        return self.script._reject_unsupported(
            [_normalize(m) for m in messages],
            _tool_names(kwargs.get("tools")),
            "langchain",
            detail,
        )

    async def _aserve_parts(
        self,
        messages: list[BaseMessage],
        kwargs: dict[str, Any],
        build: Callable[[AIMessage], Any],
    ) -> tuple[Any, Callable[[], None]]:
        if not self.script._next_step_computes():
            return self._serve_parts(messages, kwargs, None, build)
        # A step whose arguments are computed runs the user's function, which may block:
        # run it off the event loop so the run's deadline can still fire. If the caller
        # stops waiting first, the request is recorded as late, not served.
        abandoned = threading.Event()
        try:
            parts: tuple[Any, Callable[[], None]] = await asyncio.to_thread(
                self._serve_parts, messages, kwargs, abandoned, build
            )
        except asyncio.CancelledError:
            abandoned.set()
            raise
        return parts

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        chunk, returned = self._serve_parts(messages, kwargs, None, _generation_chunk)
        # Returned just before yielding: callbacks can act on the chunk immediately.
        returned()
        generation_chunk: ChatGenerationChunk = chunk
        yield generation_chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        chunk, returned = await self._aserve_parts(messages, kwargs, _generation_chunk)
        # Returned once the event loop has it: a cancelled wait never hands it back.
        returned()
        generation_chunk: ChatGenerationChunk = chunk
        yield generation_chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._serve(messages, kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result, returned = await self._aserve_parts(messages, kwargs, _chat_result)
        # Returned once the event loop has it: a cancelled wait never hands it back.
        returned()
        chat_result: ChatResult = result
        return chat_result


__all__ = ["ScriptedChatModel"]
