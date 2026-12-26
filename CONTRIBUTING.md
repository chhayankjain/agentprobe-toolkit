# Contributing to AgentProbe Toolkit

Thanks for your interest in contributing! Here's how to get started.

## Development Setup

```bash
# Clone and install
git clone https://github.com/chhayankjain/agentprobe-toolkit.git
cd agentprobe-toolkit
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plotting]"   # no model or API key needed for the offline suite

# Run tests
pytest tests/ examples/your_agent -v -m "not slow and not integration"

# With coverage (CI fails below the floor in pyproject.toml)
pytest tests/ -m "not slow and not integration" --cov

# The AutoGen adapter tests need pyautogen 0.1.14 and openai<1, which conflict
# with langchain-openai: run them in a separate venv with `pip install -e ".[dev,autogen]"`

# Run linter
ruff check agentprobe/ tests/ examples/
ruff format --check agentprobe/ tests/ examples/

# Type check (strict; CI fails on any error)
mypy agentprobe/ tests/test_public_types.py
```

### One command per check

[`nox`](https://nox.thea.codes/) runs the same commands as CI, each in its own venv. It comes with the `dev` extra, and `noxfile.py` mirrors `.github/workflows/ci.yml`, so a green `nox` locally is the command set your pull request runs:

```bash
nox                                # tests on every installed Python, then lint and typecheck
nox -s tests --python 3.13         # one Python, like one CI matrix job
nox -s lint                        # ruff check and ruff format --check
nox -s typecheck                   # mypy, strict
nox -s docs                        # the strict MkDocs build the docs workflow runs
nox -s sdist_tests                 # build the sdist, then run the suite and the offline examples from it
```

The `tests` session runs the offline test suite and the offline example suites, as the test job does; `sdist_tests` runs them again from the built sdist.

## Where to start

- [ROADMAP.md](ROADMAP.md) explains what we're building and why, milestone by milestone.
- [Good first issues](https://github.com/chhayankjain/agentprobe-toolkit/labels/good%20first%20issue) are small and need no model or API key.
- Every roadmap issue has **Why / Scope / Acceptance criteria / Where to start / Size**. Comment to claim one. We aim to reply within two working days; see the [maintainer service targets](ROADMAP.md#maintainer-service-targets), including what happens when maintainers are away.
- Have a real agent? Trying AgentProbe Toolkit on it and reporting friction (#68) is the most valuable contribution right now.
- [GOVERNANCE.md](GOVERNANCE.md) describes the roles (contributor, triager, reviewer, maintainer) and how to take on more; current maintainers are in [MAINTAINERS.md](MAINTAINERS.md).
- Changing the stable API? Read the [API stability policy](docs/stability.md) first: removals and renames need a deprecation, and `tests/test_api_snapshot.py` shows exactly what changed.

## Workflow

1. Fork the repo and create a branch from `main`
2. Make your changes
3. Add or update tests as needed
4. Run the offline tests and lint/format checks above
5. Open a pull request against `main`

## Code Style

- We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting
- Line length: 100 characters
- Library changes must pass the strict mypy check shown above. Add appropriate annotations to new or changed library APIs.
- Keep changes focused — one feature or fix per PR

## Running Experiments

Experiments require [Ollama](https://ollama.ai) running locally:

```bash
pip install -e ".[ollama]"
ollama pull llama3.1
python research/experiments/run_experiment_v2.py --frameworks langgraph --model llama3.1 --seed 42
```

## Docs site

The docs site (https://agentprobe-toolkit.pages.dev/) is built with MkDocs from `docs/` and `mkdocs.yml`, and deployed to Cloudflare Pages from `main` by `.github/workflows/docs.yml` (secrets `CLOUDFLARE_API_TOKEN`, with only *Cloudflare Pages: Edit*, and `CLOUDFLARE_ACCOUNT_ID`, stored in the `docs-production` environment, which only `main` can use). The old GitHub Pages address serves redirects to it. Other branches don't deploy. To preview it locally:

```bash
pip install -e ".[docs]"
mkdocs serve        # http://127.0.0.1:8000
mkdocs build --strict
```

Code blocks fenced as ```` ```python ```` in `docs/getting-started.md` and `docs/guides/` are **run by the test suite** (`tests/test_docs_examples.py`): each page's blocks execute in order and every `test_*` function they define is called. Keep them self-contained. Fence illustrative fragments (code that imports your own agent, for example) as ```` ```py ````; they render the same and are not run.

## Reporting Issues

- Use the [bug report template](https://github.com/chhayankjain/agentprobe-toolkit/issues/new?template=bug_report.yml) for bugs
- Use the [feature request template](https://github.com/chhayankjain/agentprobe-toolkit/issues/new?template=feature_request.yml) for ideas

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
