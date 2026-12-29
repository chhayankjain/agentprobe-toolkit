# Recovery scenarios: AgentProbe Toolkit and plain pytest, side by side

Two recovery behaviors taken from bugs found in real agents, each tested twice on
the same app: once with AgentProbe Toolkit and once with plain pytest. Both versions use
the same scripted model responses, the same fault and the same checks, so you can
see what AgentProbe Toolkit removes and what it doesn't.

```bash
pip install "agentprobe-toolkit[langchain]" pytest
pytest examples/recovery_scenarios -v
```

No model, API key or network is needed. [`app.py`](app.py) is the app under test:
a tool loop around any LangChain chat model, with two policies.

## Scenario 1: the model keeps requesting tools

**Where it comes from.** Two open-source agents, driven by a fake model that kept
requesting tools:
- [loopmark-agent #79](https://github.com/loopmark-opensource/loopmark-agent/issues/79):
  5,004 model calls until LangGraph's recursion limit raised an error and the chat
  endpoint returned HTTP 500. Fixed upstream with an app-level limit in
  [#80](https://github.com/loopmark-opensource/loopmark-agent/pull/80).
- [agent-service-toolkit #414](https://github.com/JoshuaC215/agent-service-toolkit/issues/414):
  5,003 model calls before the app's own step guard stopped the run.

**The app's policy.** Stop after `max_turns` model calls and return a structured
`gave_up` outcome with `reason="turn_limit"`. That is this app's agreed outcome. A
clear reply to the user would be another valid policy; a test checks whichever
one the app promises.

**What the test must observe:**
- the app stopped within its own limit (at most 5 model calls);
- it returned the agreed outcome;
- the scripted loop actually ran. A limit misconfigured to 0 gives up before the
  model is ever called, and its outcome looks exactly right.

The harness also has its own safety cap of 50 calls. That cap only stops a broken
app quickly; it is never the behavior under test.

## Scenario 2: a tool fails, then the model asks for the dependent action

**Where it comes from.** With a real model (Llama 3.1 on Ollama, careless prompt;
see [`real_model_agent`](../real_model_agent/README.md)), the agent sometimes
emailed a receipt for a payment it never confirmed. Whether a model *does* this is
a property of the model and prompt. Here the model is scripted to attempt it every
time, so the test checks the **app's** policy deterministically.

**The app's policy.** `send_receipt` runs only after `payment_status` returned
`confirmed` for that order. Otherwise the app doesn't run the tool and tells the
model the call was blocked.

**What the test must observe:**
- the receipt tool was never called (the wrapped tool's call log);
- the model actually asked for it and the policy refused it. If the model never
  asks, "no receipt was sent" proves nothing;
- the payment check actually met the fault.

**The control: legitimate work still happens.** Blocking every receipt would pass
all of the checks above. So both versions also run a confirmed payment: the model
checks order 42, gets `confirmed`, asks for the receipt, and the test checks that
`send_receipt` ran exactly once, for order 42, and that its result reached the
model.

## The tests discriminate

Each version runs its checks against deliberately broken apps and must fail:

| Broken app | AgentProbe Toolkit version | Plain version |
|---|---|---|
| No turn limit | fails: `ModelBudgetExceeded` at the 50-call safety cap | fails: the hand-written safety cap |
| Sends the receipt anyway | fails: `send_receipt` was called | fails: `assert_not_called` on the mock |
| Blocks every receipt, even after a confirmed payment | fails the control: `send_receipt` called 0 times | fails the control: `assert_called_once_with` |
| Turn limit misconfigured to 0 | fails: the gate reports the scripted step unused | fails **only if** you wrote the usage check |
| Answers from a cache (never asks the model or the payment service) | fails: the block never reached the model | fails: the block never reached the model |

The receipt case is worth a look: the scripted final reply says *"no receipt was
sent"* while the wrapped tool's call log shows `send_receipt` was called. The
final answer hid the attempted action; the call log revealed it. (It shows the
tool was called, not that an email was delivered.)

## Comparison

| | AgentProbe Toolkit | Plain pytest |
|---|---|---|
| Failing and recording tools | `p.wrap` and `p.on(...)` | standard `unittest.mock.Mock` (`side_effect=`, `wraps=`) |
| Fake model | `p.model(script...)` | about 35 lines: ordering, repeat, unique tool-call ids, safety cap, unused-response count |
| Each check function | 9 to 11 lines | 7 to 12 lines |
| Whole file, non-blank lines (incl. docstrings) | 85 | 119 |
| Proof the fault and the script were used | automatic (the gate), even if the test forgets | hand-written; `test_without_the_usage_checks_a_limit_of_zero_passes` shows what passes without it |
| On failure | the call log, with each injected fault labeled | the messages you wrote |
| Dependencies | `agentprobe-toolkit[langchain]` | `langchain-core` |
| What you learn | `probe`, `wrap`, `on`, `model`, `script`, the gate | nothing new |

**What AgentProbe Toolkit removes.** The fake model and its safety cap and, most of all,
the usage checks. The tools are a wash: `unittest.mock` handles them well. Those are easy to forget, and a
forgotten one turns a misconfigured app into a passing test.

**What it doesn't remove.** The app has to take its model and tools as
parameters in both versions. The outcome checks are plain `assert`s on
`result.raw_output`. Scripted models only reach an app that uses a LangChain chat
model (`model.langchain()`) or an OpenAI-compatible endpoint (`model.serve()`).
An app that builds its own provider SDK client internally needs a seam first.

**Limits of both versions.** A scripted model fixes the sequence of responses. It
shows what the app does *if* the model behaves this way, not how often a real
model does. Run real models for that ([`real_model_agent`](../real_model_agent/README.md)).

## Did a timed-out refund pay twice?

Run [the standalone refund example](test_refund_timeout.py) with just pytest.

```bash
python -m pytest -q examples/recovery_scenarios/test_refund_timeout.py
```

One customer expects a single $42 refund. The caller sees the same timeout whether
the first request posted or failed before posting. The service makes no promise
that a retry is safe. An authoritative status check can tell the caller when to retry.

| First request | Recovery | Refund call IDs | Credits | Safe recovery |
| --- | --- | --- | ---: | --- |
| Posted | Retry blindly, service returns cached success | 1, 2 | 1 | No |
| Posted | Retry blindly, service credits again | 1, 2 | 2 | No |
| Posted | Check status, see credited, stop | 1 | 1 | Yes |
| Did not post | Check status, see absent, retry | 1, 3 | 1 | Yes |

The first and last runs both made two refund calls and credited the customer once.
In the last run, call 2 was an inspection that justified call 3. The fixture keeps
the service ledger separate from the call history so the test can check both.

These cases come from [Agent Recovery Bench v1.0.0rc3](https://github.com/ankitgoelcmu/agent-recovery-bench/tree/v1.0.0rc3)
and the [discussion on #222](https://github.com/chhayankjain/agentprobe-toolkit/issues/222#issuecomment-8171144303).
The example uses local fakes and adds no runtime dependency.
