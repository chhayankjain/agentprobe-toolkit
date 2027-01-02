import pytest

from agentprobe.errors import ProbeError
from agentprobe.sweep import sweep


def lookup():
    pass


@pytest.mark.parametrize(
    "value",
    ["my_app.tools:TOOLS", {"lookup": lookup}, [{"lookup": lookup}], lookup],
)
def test_bad_tools_from_raises_probe_error(value):
    with pytest.raises(ProbeError, match="tools_from takes a list"):
        sweep(lambda q: q, "q", tools_from=value)
