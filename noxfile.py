"""The checks CI runs, runnable locally as one command each.

Every session mirrors one job in .github/workflows/ci.yml, so `nox -s lint`
locally runs the same command as the lint job on a pull request.

    nox                      # tests on the installed Pythons, lint, typecheck
    nox -s tests --python 3.13
    nox -s docs              # the MkDocs build the docs workflow runs
    nox -s sdist_tests       # the suites, run from a built sdist like CI does
    nox -s previous_release  # the last release's tests against this code
"""

import glob
import os
import shlex
import tempfile
from pathlib import Path

import nox

nox.options.sessions = ["tests", "lint", "typecheck"]
nox.options.reuse_existing_virtualenvs = True

PYTHONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]

# The offline suite: no model, no API key, no network.
OFFLINE = "not slow and not integration"

# Examples that run offline; the rest need a provider key.
OFFLINE_EXAMPLES = [
    "examples/your_agent",
    "examples/retry_policies",
    "examples/recovery_scenarios",
    "examples/existing_app",
    "examples/sweep",
]


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """The offline suite and the offline example suites, as the test job runs them."""
    session.install(
        "-e",
        ".[dev,plotting]",
        "langchain-openai",
        "langchain-mcp-adapters",
        "pydantic-ai-slim[openai]",
        "anthropic",
        # Pinned: LiteLLM releases often (a few releases on PyPI were once compromised),
        # so the suite runs on a version that was checked. compat.yml tries the latest.
        "litellm==1.115.0",
    )
    # The scripted-model client tests (OpenAI SDK, pydantic-ai, LiteLLM) must run, never skip.
    session.env["AGENTPROBE_REQUIRE_CLIENTS"] = "1"
    # CI measures coverage on 3.12 only, through COVERAGE_ARGS.
    coverage = shlex.split(os.environ.get("COVERAGE_ARGS", ""))
    session.run("pytest", "tests/", "-v", "--tb=short", "-m", OFFLINE, *coverage)
    session.run(
        "pytest",
        *OFFLINE_EXAMPLES,
        "-v",
        "--tb=short",
        "--junitxml=agentprobe-example.xml",
    )
    # The real-model and third-party examples need a key, so only their offline
    # tests run; compiling them catches syntax errors that collection would skip.
    keyed = [
        *Path("examples/real_model_agent").glob("*.py"),
        *Path("examples/third_party_agent").glob("*.py"),
    ]
    session.run("python", "-m", "py_compile", *map(str, sorted(keyed)))


@nox.session(python="3.12")
def previous_release(session: nox.Session) -> None:
    """The previous release's tests against this code: a failure is a regression, or an
    intended change listed in .github/compat/expected_changes.txt."""
    session.install(
        "-e",
        ".[dev,plotting]",
        "langchain-openai",
        "langchain-mcp-adapters",
        "pydantic-ai-slim[openai]",
        "anthropic",
        "litellm==1.115.0",
    )
    session.run("python", ".github/scripts/previous_release_tests.py", *session.posargs)
    session.run(
        "pytest",
        "examples/real_model_agent",
        "examples/third_party_agent",
        "-v",
        "--tb=short",
        "-m",
        OFFLINE,
    )


@nox.session
def lint(session: nox.Session) -> None:
    """Ruff check and ruff format check."""
    session.install("ruff")
    session.run("ruff", "check", "agentprobe/", "tests/", "examples/")
    session.run("ruff", "format", "--check", "agentprobe/", "tests/", "examples/")


@nox.session
def typecheck(session: nox.Session) -> None:
    """Strict mypy over the package and the types users see."""
    session.install("-e", ".[dev,plotting]")
    session.run("mypy", "agentprobe/", "tests/test_public_types.py")


@nox.session
def docs(session: nox.Session) -> None:
    """The strict MkDocs build the docs workflow runs before deploying."""
    session.install("-e", ".[docs]")
    session.run("mkdocs", "build", "--strict")


@nox.session
def sdist_tests(session: nox.Session) -> None:
    """Build the sdist and run the bundled suites from it, as CI does."""
    session.install("build")
    session.run("python", "-m", "build", "--sdist")
    tarball = max(glob.glob("dist/*.tar.gz"), key=os.path.getmtime)
    with tempfile.TemporaryDirectory() as extracted:
        session.run("tar", "-xzf", tarball, "-C", extracted, "--strip-components=1", external=True)
        with session.chdir(extracted):
            for required in ("docs/instrumentation.md", "CONTRIBUTING.md"):
                if not os.path.isfile(required):
                    session.error(f"the sdist is missing {required}")
            session.install(".[dev,plotting]", "langchain-openai")
            session.run("pytest", "tests/", "-q", "-m", OFFLINE)
            session.run("pytest", *OFFLINE_EXAMPLES, "-q")
