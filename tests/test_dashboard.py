"""Benchmark batches export only observations supported by the runner's evidence."""

import pytest

prometheus = pytest.importorskip("prometheus_client")

from agentprobe.observer import dashboard  # noqa: E402


@pytest.fixture
def metrics(monkeypatch):
    from functools import partial

    registry = prometheus.CollectorRegistry()
    for name in ("Counter", "Gauge", "Histogram"):
        monkeypatch.setattr(dashboard, name, partial(getattr(prometheus, name), registry=registry))

    def sample(name, **labels):
        return registry.get_sample_value("agentprobe_" + name, {"framework": "demo", **labels})

    return dashboard.PrometheusExporter(), sample


def test_excluded_trials_cannot_create_failures_or_tool_calls(metrics):
    exporter, sample = metrics
    rows = [
        dict(status=status, success=status == "completed", latency_ms=50, trial_tool_calls=0)
        for status in ("completed", "skipped", "backend_error", "harness_error")
    ]
    exporter.record_benchmark_run(dict(framework="demo", task="find", runs=rows))
    assert sample("failure_rate") == 0
    assert sample("latency_seconds_count", task="find") == 1
    assert sample("task_success_total", task="find") == 1
    assert sample("task_failure_total", task="find") is None
    for result in ("success", "failure", "unknown"):
        assert sample("tool_call_total", task="find", result=result) is None


def test_runner_json_counts_calls_without_guessing_individual_outcomes(metrics):
    exporter, sample = metrics
    exporter.record_benchmark_run(
        [
            dict(
                framework="demo",
                task="find",
                success=False,
                recovered=True,
                recovery_latency_ms=1500,
                trial_tool_calls=3,
                recovery_tool_calls=2,
            ),
            dict(framework="demo", task="other", success=True),
            dict(framework="second", task="other", success=True),
        ]
    )
    assert sample("failure_rate") == 0.5
    assert sample("failure_rate", framework="second") == 0
    assert sample("mttr_seconds") == 1.5
    assert sample("tool_call_total", task="find", result="unknown") == 5
    assert sample("tool_call_total", task="other", result="success") is None
    assert sample("tool_failure_total", task="find", failure_type="none") is None


def test_batch_gauges_do_not_retain_stale_values(metrics):
    exporter, sample = metrics
    batch = dict(framework="demo", task="find")
    exporter.record_benchmark_run(
        dict(batch, runs=[dict(success=False, recovered=True, recovery_latency_ms=100)])
    )
    assert sample("mttr_seconds") == 0.1
    exporter.record_benchmark_run(dict(batch, runs=[dict(success=True)]))
    assert sample("mttr_seconds") is None
    assert sample("failure_rate") == 0
    exporter.record_benchmark_run(dict(batch, runs=[dict(status="skipped", success=False)]))
    assert sample("failure_rate") is None


def test_first_excluded_batch_handles_missing_gauge_labels(metrics, monkeypatch):
    exporter, sample = metrics

    def remove_missing(framework):
        # prometheus-client 0.21 raises when the label has never been set.
        raise KeyError(framework)

    for gauge in (exporter._failure_rate_gauge, exporter._mttr_gauge):
        monkeypatch.setattr(gauge, "remove", remove_missing)
    exporter.record_benchmark_run([dict(framework="demo", task="find", status="skipped")])
    assert sample("failure_rate") is None
    assert sample("mttr_seconds") is None


def test_task_outcomes_and_direct_tool_observations_remain_distinct(metrics):
    exporter, sample = metrics
    exporter.record_benchmark_run(
        [
            dict(framework="demo", task="find", success=success, trial_tool_calls=2)
            for success in (True, False)
        ]
    )
    assert sample("task_success_total", task="find") == 1
    assert sample("task_failure_total", task="find") == 1
    assert sample("tool_call_total", task="find", result="unknown") == 4
    exporter.record_tool_call("demo", "find", True)
    exporter.record_tool_call("demo", "find", False, failure_type="timeout")
    assert sample("tool_call_total", task="find", result="success") == 1
    assert sample("tool_call_total", task="find", result="failure") == 1
    assert sample("tool_failure_total", task="find", failure_type="timeout") == 1


@pytest.mark.parametrize("next_batch", [[], [dict(framework="other", success=True)]])
def test_absent_framework_loses_batch_gauges_but_keeps_totals(metrics, next_batch):
    exporter, sample = metrics
    exporter.set_failure_rate("manual", 0.25)
    exporter.record_benchmark_run(
        [
            dict(
                framework="demo",
                task="find",
                success=False,
                recovered=True,
                recovery_latency_ms=500,
                trial_tool_calls=2,
            )
        ]
    )
    assert sample("failure_rate") == 1
    assert sample("mttr_seconds") == 0.5

    exporter.record_benchmark_run(next_batch)
    assert sample("failure_rate") is None
    assert sample("mttr_seconds") is None
    assert sample("task_failure_total", task="find") == 1
    assert sample("tool_call_total", task="find", result="unknown") == 2
    assert sample("latency_seconds_count", task="find") == 1
    assert sample("failure_rate", framework="manual") == 0.25
    if next_batch:
        assert sample("failure_rate", framework="other") == 0
