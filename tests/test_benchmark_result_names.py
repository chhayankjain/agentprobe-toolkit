"""Results saved under names with dots don't replace each other."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentprobe.benchmark.runner import BenchmarkRunner


@pytest.mark.parametrize(
    ("name", "stem"),
    [("run0.05", "run0.05"), ("run0.3", "run0.3"), ("run.csv", "run"), ("run.json", "run")],
)
def test_a_dot_in_the_name_is_kept(tmp_path: Path, name: str, stem: str) -> None:
    BenchmarkRunner._save(None, [], str(tmp_path / name))  # type: ignore[arg-type]
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{stem}.csv", f"{stem}.json"]
