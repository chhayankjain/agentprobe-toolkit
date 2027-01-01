"""What the sweep's scripted model and stubbed tools say."""

from __future__ import annotations

REPLY = "AgentProbe sweep: final reply."

#: The first question's answer in the stale-answer scenario, where the model gives it only
#: once: any other reply (a retry, a fallback the app asks the model for) reads differently.
FIRST_REPLY = "AgentProbe sweep: answer to the first question."

FOLLOWUP_QUESTION = "AgentProbe sweep follow-up: what is 2 + 2?"

FOLLOWUP_REPLY = "AgentProbe sweep: 2 + 2 = 4."

STUB_RESULT = "AgentProbe stub result: no data."

#: The text the model writes next to its tool call in the narration scenario.
NARRATION = "AgentProbe sweep: let me check that for you."

#: Every scenario that uses an error text from ``tools_catch_errors`` says so in its name:
#: the text is the user's declaration, and the tool's own code never runs.
SIMULATED = "simulated error response, declared"

MISSING_TOOL = "agentprobe_missing_tool"
