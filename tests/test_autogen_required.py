"""CI's ``autogen`` job sets ``AGENTPROBE_REQUIRE_AUTOGEN=1``: pyautogen 0.1.14 must
import there, so the AutoGen adapter tests (which use ``pytest.importorskip``)
run instead of skipping."""

from __future__ import annotations

import os

import pytest

REQUIRED = os.environ.get("AGENTPROBE_REQUIRE_AUTOGEN") == "1"


@pytest.mark.skipif(not REQUIRED, reason="only in CI's autogen job")
def test_autogen_is_installed() -> None:
    import autogen
    import openai

    assert autogen.__version__ == "0.1.14"
    assert int(openai.__version__.split(".")[0]) < 1
