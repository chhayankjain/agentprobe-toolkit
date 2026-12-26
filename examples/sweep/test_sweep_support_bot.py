"""One test per bot: the sweep runs the standard failures with no scenarios and no wiring."""

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-never-used")  # the sweep intercepts the model
pytest.importorskip("langchain_openai")

from support_bot import build_chat, chat  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# Every page that shows this example's sweep output. The output is published as real, so a
# change to the sweep's wording has to update these pages too.
PAGES = ["README.md", "examples/sweep/README.md", "docs/getting-started.md", "docs/guides/adopt.md"]


@pytest.fixture(scope="module")
def default_report():
    return sweep(build_chat(hardened=False), "Where is order 42?")


def test_the_hardened_bot_survives_the_sweep():
    sweep(chat, "Where is order 42?").assert_ok()


def test_the_default_setup_is_caught(default_report):
    print(default_report)
    assert set(default_report.causes()) >= {"tool_failure", "unbounded"}


@pytest.mark.parametrize("page", PAGES)
def test_the_published_output_matches_a_real_run(default_report, page):
    path = REPO / page
    if not path.exists():  # an installed copy of the examples, without the docs
        pytest.skip(f"{page} isn't here")
    blocks = re.findall(r"```text\n(AgentProbe sweep:.*?)\n```", path.read_text(), re.S)
    assert blocks, f"{page} no longer shows the sweep output; update PAGES"
    output = str(default_report)
    for block in blocks:
        assert block in output, f"{page} shows sweep output that a real run doesn't print"


def test_homepage_comparison_matches_both_runs(default_report):
    page = REPO / "docs/index.md"
    if not page.exists():
        pytest.skip("the docs aren't here")
    text = page.read_text()
    fixed = sweep(chat, "Where is order 42?")
    for report in (default_report, fixed):
        assert str(report).splitlines()[0] in text
    for line in str(default_report).splitlines():
        if line.startswith(("1. ", "2. ", "3. ")):
            assert line in text
    fixed.assert_ok()
