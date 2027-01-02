# Examples

| File | What it shows | Needs |
|---|---|---|
| `quickstart.py` | Inject seeded faults into a LangGraph agent, run a 10-run benchmark, print metrics and the span-linked injection log | nothing: uses the scripted model |
| [`your_agent/`](your_agent/README.md) | Test an existing agent's tools with deterministic scenarios, assertions, and a pytest CI workflow; `demo.py` shows a crash-only check passing on a buggy agent while an outcome check fails it | pytest; no model or API key |
| [`retry_policies/`](retry_policies/demo.py) | Compare timeout-only and rate-limit-aware retries with a scripted model and recorded delays | LangChain Core; no model service or API key |
| [`recovery_scenarios/`](recovery_scenarios/README.md) | Two recovery policies from real bugs (a tool loop stops at the app's own limit; no receipt after a failed payment check), each tested with AgentProbe Toolkit and with plain pytest side by side, with a comparison | LangChain Core; no model or API key |
| [`langgraph_step_limit/`](langgraph_step_limit/README.md) | One message to the same LangGraph agent makes 13 model calls or 5,000, depending on the LangGraph version; a one-call test holds it to a budget | LangGraph, `langchain-openai`; no API key |
| [`third_party_agent/`](third_party_agent/README.md) | Fault tests on an agent we don't own (a LangGraph tutorial email assistant), without editing its code; found the bug in the [case study](../docs/case-studies/agents-from-scratch.md) | a checkout of the upstream repo; Ollama |
| [`real_model_agent/`](real_model_agent/README.md) | The same tests on a real LLM agent (LangChain `create_agent` on local Ollama), with results across models and prompts | Ollama; `langchain>=1.5`; no API key |

Run the benchmark example from a clone with `python examples/quickstart.py`, or run the packaged demo with `python -m agentprobe.demo` (both need `pip install "agentprobe-toolkit[research]"`) (`--fault`, `--p`, `--runs`, `--seed` flags). The demo also grades the final calculator answer. For tests of your own agent, start with the [`your_agent` tutorial](your_agent/README.md).

The experiment scripts behind the paper live in `../experiments/`.
