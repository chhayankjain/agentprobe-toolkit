"""Count the model calls for one message when the model never stops calling a tool.

The model is a script: nothing is sent to OpenAI and no tokens are billed.
"""

import os
from importlib.metadata import version

# ChatOpenAI wants a key when it's created. It's never used.
os.environ.setdefault("OPENAI_API_KEY", "offline")

import looping_agent  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402


class LoopingModel:
    calls = 0

    def invoke(self, messages):
        self.calls += 1
        call = {
            "name": "search_orders",
            "args": {"query": f"order {self.calls}"},
            "id": f"call_{self.calls}",
        }
        return AIMessage("", tool_calls=[call])


if __name__ == "__main__":
    print(f"langgraph {version('langgraph')}")
    for label, chat in (
        ("default limit", looping_agent.chat_default_limit),
        ("recursion_limit=25", looping_agent.chat),
    ):
        looping_agent.model = LoopingModel()
        reply = chat("Where is my order?")
        print(f"  {label}: {looping_agent.model.calls:,} model calls, reply: {reply}")
