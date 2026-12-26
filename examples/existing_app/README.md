# An existing app without test hooks

A small support agent written the way many apps are: the model comes from a
factory, the agent module imports that factory and the tool list by name, and
the built agent is cached. [`test_support_app.py`](test_support_app.py) shows
where AgentProbe Toolkit's wrapped tools and scripted model go in such an app. The guide
[Use AgentProbe Toolkit with an existing app](../../docs/guides/existing-app.md) explains
each step.

```bash
pip install "agentprobe-toolkit[langchain]" pytest
pytest examples/existing_app -v
```

No model, API key or network is needed.

| Test | Shows |
|---|---|
| `test_a_failed_refund_is_reported_not_confirmed` | Replacing the model factory and the tool list where `agent.py` uses them |
| `test_patching_the_defining_module_misses_the_agent` | Why patching `llm.get_model` has no effect on `agent.py` |
| `test_a_cached_agent_keeps_what_it_was_built_with` | Why the cached agent is cleared before and after each test |
