# One message, 13 model calls or 5,000

LangGraph's default step limit went from 25 to 10,000 in version 1.0.6. An agent that catches
`GraphRecursionError` but never sets its own limit still gives the same reply when a model keeps
calling tools. It just makes far more model calls first.

`looping_agent.py` is one small agent with two entry points: `chat_default_limit` relies on the
default, and `chat` sets `recursion_limit=25`. `count_calls.py` gives it a scripted model that
never stops calling a tool, and counts the calls for one message:

| LangGraph | Default step limit | Model calls | With `recursion_limit=25` |
|---|---|---|---|
| 1.0.5 | 25 | 13 | 13 |
| 1.0.6 | 10,000 | 5,000 | 13 |
| 1.3.6 | 10,007 | 5,004 | 13 |

Everything runs offline. No model API is called, and no tokens are billed.

## Run it

From this folder, with Python 3.11 or newer:

```bash
pip install "agentprobe-toolkit[langchain]==1.12.0" "langchain-openai==1.8.11" "langgraph==1.3.6" pytest
python count_calls.py
pytest -v
```

`ChatOpenAI` needs a key when it's created, so the script and the tests set a placeholder.

For the older versions, use a separate environment for each. AgentProbe Toolkit's `langchain`
extra needs a newer LangGraph, so install only what `count_calls.py` uses:

```bash
pip install "langgraph==1.0.5" "langgraph-prebuilt==1.0.5" "langchain-openai==1.8.11"
pip install "langgraph==1.0.6" "langgraph-prebuilt==1.0.6" "langchain-openai==1.8.11"
```

LangGraph's own supporting packages also differ between these environments. The default limit is
the documented change, and setting the limit brings every version back to 13.

## Keep it in CI

```python
def test_a_looping_model_is_stopped():
    sweep(
        chat,
        "Where is my order?",
        include=["stuck"],
        max_model_calls=13,
        over_budget="fail",
    ).assert_ok()
```

`max_model_calls` is your budget for one message. By default, going over it is only a warning, and
the sweep fails an agent that is still calling tools after 60 model calls. With
`over_budget="fail"`, 14 calls fail the test.

LangGraph's docs: [recursion limit](https://docs.langchain.com/oss/python/langgraph/graph-api#recursion-limit).
