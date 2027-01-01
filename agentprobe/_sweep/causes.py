"""Every problem the sweep can report, with its usual fix."""

from __future__ import annotations

#: Every problem the sweep can report: a title and the usual fix.
CAUSES: dict[str, tuple[str, str]] = {
    "escaped": (
        "Tool code may have run outside AgentProbe",
        "a tool result reached the model without going through the stub, so real tool code "
        "may have run. The sweep stopped. Register the code that answered the call with "
        "tools_from (or, in a LangChain app, use a LangChain tool). If the agent's argument "
        "validation answered "
        "instead (LangChain's handle_validation_error, for one), give the tool arguments "
        "that pass it with overrides=.",
    ),
    "hang": (
        "The agent didn't finish in time",
        "a request that never returns ties up a worker and the user; give the agent a "
        "deadline. The sweep stopped there: it refuses a stuck thread's later calls and "
        "cancels a stuck async run.",
    ),
    "baseline": (
        "The agent fails even without faults",
        "fix the normal path first; the sweep can't run the other scenarios until it works.",
    ),
    "tool_failure": (
        "If a tool raises, the request ends",
        "catch tool exceptions and send the error back to the model "
        "(LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). "
        "The sweep raised these errors in place of the tools, so their own code didn't run: "
        "a tool that already catches its errors and returns a message can't end the request "
        "this way.",
    ),
    "crash": (
        "The request ends with an exception where nothing was made to fail",
        "the agent raised on a step the sweep didn't break: a normal tool call, or two tool "
        "calls at once. Fix that crash first; the scenarios it blocked weren't tested.",
    ),
    "error_reply": (
        "A tool's error message ends the request",
        "a tool that returns an error message expects it to go back to the model; don't "
        "raise on it. The message was the one declared in tools_catch_errors, returned by "
        "the sweep in place of the tool (simulated, not verified).",
    ),
    "not_delivered": (
        "A tool result doesn't reach the model",
        "send each tool result back to the model under its own tool-call ID, in the next "
        "request; a retry needs its own result too.",
    ),
    "result_replaced": (
        "The app changes or replaces a tool's result before the model sees it",
        "the model got the app's own text under the tool-call ID instead of the tool's "
        "message (an edited copy, or a loop guard's own text). If that's on purpose, check "
        "the model is still told what happened; otherwise send the tool's own result back.",
    ),
    "slow_dropped": (
        "A slow tool's result never reaches the model",
        "keep waiting for a tool that is still running. A keepalive or progress timer must "
        "not cancel the pending read: asyncio.wait_for cancels what it waits on, so keep one "
        "pending task and wait on it with asyncio.wait. If the app has a deadline, tell the "
        "user the tool didn't finish instead of ending quietly.",
    ),
    "slow_crash": (
        "A slow tool ends the request",
        "when a deadline stops a slow tool, catch it and reply (or send the timeout back to "
        "the model as the tool's result) instead of raising.",
    ),
    "empty_result": (
        "An empty tool result ends the request",
        "handle an empty or missing result before using it.",
    ),
    "unknown_tool": (
        "A tool name the model invents ends the request",
        "look tools up with .get() and send 'unknown tool' back to the model.",
    ),
    "invalid_args": (
        "Invalid tool arguments end the request",
        "send the validation error back to the model instead of raising it.",
    ),
    "repeat": (
        "A failed call makes calls that already succeeded run again",
        "retry the failed call, not the whole batch (no node-level retry around several "
        "tool calls); a repeated call can repeat a side effect.",
    ),
    "duplicate_effect": (
        "The app repeats an action that may have already gone through",
        "a timeout doesn't mean the action failed: the charge, refund or message may have "
        "gone through before the reply was lost. Don't retry such a tool automatically. Check "
        "its status first, or send the same idempotency key with every attempt.",
    ),
    "unbounded": (
        "A model that keeps calling tools isn't stopped cleanly",
        "set a step limit (LangGraph: recursion_limit) and return a clear reply when it's "
        "reached, instead of an error.",
    ),
    "over_budget": (
        "A model that keeps calling tools goes over the model-call budget",
        "lower the app's own limit to the budget (LangChain: "
        "ModelCallLimitMiddleware(run_limit=...); LangGraph: recursion_limit), and reply "
        "clearly when it's reached.",
    ),
    "raw_error": (
        "The user gets the tool's raw error as the reply",
        "catch the error and send the user your own message: what failed, and what they can "
        "do. The raw text of an exception (or of the tool's error message) is for logs.",
    ),
    "raw_model_error": (
        "The user gets the model provider's raw error as the reply",
        "catch the provider's exception and send the user your own message, such as \"I can't "
        'answer right now, please try again". The raw text is for logs.',
    ),
    "model_retry_loop": (
        "The app keeps asking a model that is down",
        "limit the retries of a failed model call (the OpenAI and Anthropic SDKs already retry "
        "twice), wait longer before each one, and then reply with your own message.",
    ),
    "echoed_question": (
        "The user gets their own question back as the reply",
        "take the reply from the model's last answer, including one made of content blocks "
        "(OpenAI's Responses API, Anthropic with thinking), not the last message with plain "
        "text in it; when the answer is empty, send your own message instead.",
    ),
    "empty_answer": (
        "The user gets an empty reply",
        "make every path end with a visible reply: the model's answer, or your own message "
        "when a limit or an error stops the run. A streaming route must send that message "
        "too, even when no tokens were streamed.",
    ),
    "narration_as_answer": (
        "The user gets the model's narration as the answer",
        "when the model's turn after a tool result is empty, don't fall back to the text it "
        'wrote next to its tool call ("Let me check..."): ask the model again or send your '
        "own message.",
    ),
    "stale_answer": (
        "The user gets the answer to an earlier question",
        "take the reply from the current turn only: stop looking at the user's latest "
        "message, or start each turn with no saved answer. When the turn has no answer, ask "
        "the model again or send your own message.",
    ),
    "cut_off_reply": (
        "A reply cut off at the token limit isn't handled",
        'check the finish reason: "length" means the reply, and any tool call in it, is '
        "incomplete. Don't run that call: ask the model again, or send your own message. End "
        "the loop when the stream ends, whatever the finish reason.",
    ),
    "tool_result_as_answer": (
        "The user gets a tool's raw result as the answer",
        "when the model's turn after a tool result is empty, don't fall back to the last "
        "message in the conversation (the tool's output): ask the model again or send your "
        "own message.",
    ),
    "empty_reply": (
        "An empty model reply ends the request",
        "handle a reply with no text and no tool calls (route it to a final answer).",
    ),
    "lost_followup": (
        "After a failure, the next question in the same session is lost",
        "after an error, don't treat the session as interrupted: answer or discard the "
        "pending tool calls before handling the next message.",
    ),
    "unpaired_tool_call": (
        "The app sends the model a tool call without its result, or a result without its call",
        "add a result for every tool call, also when the tool fails or never ran (an error "
        "message will do), and keep each call with its result when you save or trim the "
        "conversation.",
    ),
    "followup_fails": (
        "After a failure, the next question in the same session fails too",
        "repair the session after an error (every tool call answered) before the next turn.",
    ),
}


def cause_text(cause: str) -> tuple[str, str]:
    """A cause's title and usual fix. A cause this version doesn't know (from a report a
    later 1.x saved) gets a generic title instead of failing."""
    return CAUSES.get(
        cause,
        (f"Problem {cause!r}", "see the documentation of the AgentProbe version that found it."),
    )
