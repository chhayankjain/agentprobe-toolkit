# Mutation prototype (#207)

A research prototype, not part of the `agentprobe` package: it may change or disappear. It asks
one question of an existing pytest suite, without changing the suite: **if the agent stopped
passing a tool result to the model, would any test notice?**

```bash
cd /path/to/project-under-test
python /path/to/research/mutation/mutate.py --tools-isolated --python .venv/bin/python \
    -- tests/test_agent.py              # add --plan to estimate first, --sample N --seed S to sample
```

## What it does

1. Runs the suite twice without changes. Only tests that pass both times are used, and only
   tool results seen at the same place in both runs.
2. For each **site** (one tool result in one request to one LangChain chat model), reruns that
   test with the result removed from that request only. The suite's own fake or scripted models
   are mutated too; the patch is at `BaseChatModel._generate_with_cache`.
3. Gives each site a verdict:

| Verdict | Meaning |
|---|---|
| detected | the test failed with the mutation, failed the same way a second time, and passed in a control run without it |
| survived | the mutation happened and the test still passed |
| unexercised | the site wasn't reached in the mutated run |
| inconclusive | the site changed, the failure didn't repeat the same way, or the control run didn't pass |
| invalid | pytest didn't finish normally (internal or usage error, timeout); the driver then exits 1 |

A detection says whether an **assertion** failed or the test **broke** with another exception.
A suite whose fake model crashes on the missing data is not the same as a suite that checks it.

## Limits

- **Sites are not bugs.** A surviving site means the suite wouldn't notice that tool result
  missing from that request. Some results are repeated later in the conversation or don't
  matter to what the agent should do. Count sites and unique defects separately.
- **`--tools-isolated` is your declaration**, not something the prototype checks: every site
  reruns a test, and its tools run again. The report lists the LangChain tools (`BaseTool`)
  that ran; other code the tests run isn't listed.
- Only LangChain chat models are mutated. Calls through the openai and anthropic SDKs are
  reported but can't be mutated; other integrations aren't seen at all.
- Output and the report never contain message content. Tests are named by label: a
  parametrized test's parameter values are replaced by its position (`test_x[param 2]`).

## Tests

```bash
pytest research/mutation
```
