"""``agentprobe init`` (#287): a test and a read-only workflow from the settings that worked."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")

from agentprobe import _init  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HASH = "a" * 64


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_init, "wheel_hash", lambda version: HASH)  # no network in tests
    (tmp_path / "requirements.txt").write_text("langchain-core\n")
    return tmp_path


def _init_main(*args: str) -> int:
    return _init.main(list(args))


def _workflow(project: Path) -> dict[str, Any]:
    return yaml.safe_load((project / ".github/workflows/agentprobe.yml").read_text())


def test_writes_a_read_only_pinned_workflow(project: Path) -> None:
    q = "Order #42: where is it?"  # YAML-hostile on purpose
    assert _init_main("my_app:chat", q, "--tools-from", "my_app.tools:TOOLS") == 0
    wf = _workflow(project)
    assert wf["permissions"] == {"contents": "read"}
    steps = wf["jobs"]["sweep"]["steps"]
    uses = [s["uses"] for s in steps if "uses" in s]
    assert all(re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", u) for u in uses), uses
    assert steps[0]["with"]["persist-credentials"] is False
    install = next(s["run"] for s in steps if s.get("name") == "Install")
    assert "pip install -r requirements.txt" in install
    assert f"--hash=sha256:{HASH}" in install and "--require-hashes" in install
    assert "--no-deps" in install
    sweep = next(s["run"] for s in steps if s.get("name") == "Sweep")
    assert q in sweep and "--tools-from my_app.tools:TOOLS" in sweep


def test_the_pins_are_agentprobes_own() -> None:
    workflow = ROOT / ".github/workflows/ci.yml"
    if not workflow.is_file():
        pytest.skip("the source distribution does not include GitHub workflows")
    ci = workflow.read_text()
    for pin in (_init.CHECKOUT, _init.SETUP_PYTHON):
        assert pin.split("  #")[0] in ci, pin


def test_the_test_file_runs_the_same_command(project: Path) -> None:
    args = ["my_app:chat", "q", "--include", "stuck", "--setup", "my_app.fakes:install"]
    assert _init_main(*args, "--timeout", "30") == 0
    source = (project / "tests/test_agentprobe_sweep.py").read_text()
    tree = ast.parse(source)
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.List) and len(n.elts) > 3)
    argv = [ast.literal_eval(e) for e in call.elts[1:]]
    assert argv == ["-m", "agentprobe", "sweep", *args, "--timeout", "30"]


@pytest.mark.parametrize("workflow", ["same.py", "sub/../same.py"])
def test_init_rejects_colliding_paths_before_writing(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    workflow: str,
) -> None:
    monkeypatch.setattr(_init, "wheel_hash", lambda _: pytest.fail("unexpected wheel lookup"))
    assert _init_main("app:chat", "q", "--test-path", "same.py", "--workflow-path", workflow) == 2
    assert "different files" in capsys.readouterr().err
    assert not (project / "same.py").exists()
    assert not (project / "sub").exists()


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_force_does_not_overwrite_aliased_outputs(project: Path, link: str) -> None:
    target = project / "existing"
    target.write_text("keep")
    alias = project / "alias"
    try:
        if link == "symlink":
            alias.symlink_to(target)
        else:
            alias.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"links unavailable: {exc}")
    assert (
        _init_main(
            "app:chat", "q", "--test-path", "existing", "--workflow-path", "alias", "--force"
        )
        == 2
    )
    assert target.read_text() == "keep"


def test_case_aliases_cannot_overwrite_a_new_test(project: Path) -> None:
    # A path comparison alone cannot detect an alias on a case-insensitive volume.
    insensitive = (project / "REQUIREMENTS.TXT").exists()
    result = _init_main(
        "app:chat", "q", "--test-path", "out.py", "--workflow-path", "OUT.py", "--force"
    )
    if insensitive:
        assert result == 2
        assert not (project / "out.py").exists()
    else:
        assert result == 0
        assert "def test_agentprobe_sweep" in (project / "out.py").read_text()
        assert "jobs:" in (project / "OUT.py").read_text()


def test_existing_files_are_kept(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (project / "tests").mkdir()
    (project / "tests/test_agentprobe_sweep.py").write_text("# mine\n")
    assert _init_main("my_app:chat", "q") == 2
    assert "already exists" in capsys.readouterr().err
    assert (project / "tests/test_agentprobe_sweep.py").read_text() == "# mine\n"
    assert _init_main("my_app:chat", "q", "--force") == 0


def test_without_a_hash_it_says_so(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_init, "wheel_hash", lambda version: None)
    assert _init_main("my_app:chat", "q") == 0
    assert "no wheel hash" in capsys.readouterr().err
    install = next(
        s["run"] for s in _workflow(project)["jobs"]["sweep"]["steps"] if s.get("name") == "Install"
    )
    assert "No hash was found" in install


def test_install_defaults(tmp_path: Path) -> None:
    assert _init._default_install(tmp_path).endswith("# edit: how this project installs")
    (tmp_path / "pyproject.toml").write_text("")
    assert _init._default_install(tmp_path) == "pip install ."
    (tmp_path / "requirements.txt").write_text("")
    assert _init._default_install(tmp_path) == "pip install -r requirements.txt"


def test_the_generated_test_reproduces_the_cli_result(project: Path) -> None:
    """End to end: the file init writes passes on a clean app and fails on a broken one."""
    pytest.importorskip("langchain_core")
    import importlib.metadata

    try:
        importlib.metadata.version("agentprobe-toolkit")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("the written test skips without agentprobe-toolkit installed")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    for target, expected in (("tests._cli_app:careful", 0), ("tests._cli_app:naive", 1)):
        assert _init_main(target, "Where is order 42?", "--force") == 0
        out = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                str(project / "tests/test_agentprobe_sweep.py"),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert out.returncode == expected, out.stdout[-2000:]


def test_sweep_suggests_init_with_the_same_settings() -> None:
    pytest.importorskip("langchain_core")
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe",
            "sweep",
            "tests._cli_app:careful",
            "Where is 42?",
            "--include",
            "stuck",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert (
        "Keep this sweep in CI: agentprobe init tests._cli_app:careful 'Where is 42?' "
        "--include stuck" in out.stdout
    )


def test_wheel_hash_reads_pypi_json(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json

    body = {
        "urls": [
            {"packagetype": "sdist", "digests": {"sha256": "b" * 64}},
            {"packagetype": "bdist_wheel", "digests": {"sha256": "c" * 64}},
        ]
    }
    seen: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> Any:
        seen.append(url)
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(_init.urllib.request, "urlopen", fake_urlopen)
    assert _init.wheel_hash("1.12.0") == "c" * 64
    assert seen == ["https://pypi.org/pypi/agentprobe-toolkit/1.12.0/json"]

    def offline(url: str, timeout: float) -> Any:
        raise OSError("no network")

    monkeypatch.setattr(_init.urllib.request, "urlopen", offline)
    assert _init.wheel_hash("1.12.0") is None


@pytest.mark.parametrize(
    ("args", "why"),
    [
        (["my_app:chat", "Where is ${{ secrets.OPENAI_API_KEY }}?"], "expression"),
        (["my_app:chat", "line one\nline two"], "line break"),
        (["my_app:chat", "line one\u2028line two"], "line break"),
        (["my_app:chat", "line one\u2029line two"], "line break"),
        (["my_app:chat", "line one\x85line two"], "line break"),
        (["my_app:chat", "q", "--tools-catch-errors", "find=Sorry\x7f"], "control character"),
        (["my_app:chat", "q", "--python", "${{ github.token }}"], "expression"),
        (["my_app:chat", "q", "--include", "${{ github.token }}"], "expression"),
        (["my_app:chat", "q", "--install", "pip install .\ncurl evil"], "line break"),
    ],
)
def test_values_the_workflow_cant_hold_safely_are_refused(
    project: Path, capsys: pytest.CaptureFixture[str], args: list[str], why: str
) -> None:
    assert _init_main(*args) == 2
    assert why in capsys.readouterr().err
    assert not (project / ".github").exists() and not (project / "tests").exists()


def test_a_tab_and_shell_characters_are_fine(project: Path) -> None:
    q = "Order #42:\t'why' $HOME `x` \"y\"?"
    assert _init_main("my_app:chat", q) == 0
    run = _workflow(project)["jobs"]["sweep"]["steps"][3]["run"]
    assert "${{" not in run


def test_the_test_skips_where_agentprobe_isnt_installed(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The project's own CI may not install AgentProbe: the test skips there, not fails.
    import importlib.metadata

    assert _init_main("my_app:chat", "q") == 0
    source = (project / "tests/test_agentprobe_sweep.py").read_text()

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(pytest.skip.Exception, match="agentprobe-toolkit isn't installed"):
        exec(compile(source, "test_agentprobe_sweep.py", "exec"), {"__name__": "t"})


def _git(root: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.mark.parametrize(
    ("branch", "flag", "expected"),
    [("master", None, "master"), ("main", None, "main"), ("master", "trunk", "trunk")],
)
def test_pushes_to_the_default_branch_run_the_workflow(
    project: Path, branch: str, flag: str | None, expected: str
) -> None:
    _git(project, "init", "-q", "-b", branch)
    args = ["my_app:chat", "q"] + (["--branch", flag] if flag else [])
    assert _init_main(*args) == 0
    assert _workflow(project)[True]["push"]["branches"] == [expected]  # YAML reads on: as True


def test_without_git_the_branch_is_main(project: Path) -> None:
    assert _init_main("my_app:chat", "q") == 0
    assert _workflow(project)[True]["push"]["branches"] == ["main"]


# ---- values that look like options, or break Python, and the pinned release -----------


@pytest.mark.parametrize(
    ("argv", "want"),
    [
        # A value that starts with "-" is joined with "=", or argparse reads it as an option.
        (
            [
                "my_app:chat",
                "q",
                "--extra-tool-args=-thought",
                "--include=-x",
                "--session=conv",
                "--text-reply=-orders",
                "--slow-tool",
                "lookup=1.5",
                "--loop-cap",
                "30",
                "--over-budget",
                "fail",
            ],
            [
                "my_app:chat",
                "q",
                "--include=-x",
                "--extra-tool-args=-thought",
                "--slow-tool",
                "lookup=1.5",
                "--over-budget",
                "fail",
                "--loop-cap",
                "30",
                "--session",
                "conv",
                "--text-reply=-orders",
            ],
        ),
        # A question that starts with "-" comes after "--".
        (
            ["my_app:chat", "--", "-5 apples: how many?"],
            ["--", "my_app:chat", "-5 apples: how many?"],
        ),
    ],
)
def test_the_command_init_writes_parses_back_to_the_same_settings(
    argv: list[str], want: list[str]
) -> None:
    from agentprobe._cli import parser

    args = _init.parser().parse_args(argv)
    tokens = _init.sweep_args(args)
    assert tokens == want
    again = parser().parse_args(tokens)
    for name in ("target", "question", "include", "extra_tool_args"):
        assert getattr(again, name) == getattr(args, name), name


def test_a_question_python_would_misread_stays_data(project: Path) -> None:
    # Triple quotes and a backslash escape in a docstring would break or change the file.
    q = 'Say """hi""" and \\N{BOGUS} please'
    assert _init_main("my_app:chat", q, "--extra-tool-args", 'th"""ought') == 0
    source = (project / "tests/test_agentprobe_sweep.py").read_text()
    tree = ast.parse(source)  # it parses
    doc = ast.get_docstring(tree) or ""
    assert "BOGUS" not in doc and "ought" not in doc  # no app values in the docstring
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    assert q in strings and 'th"""ought' in strings  # passed to the command unchanged


@pytest.mark.parametrize(
    ("version", "extra", "warned"),
    [("1.11.0", False, True), ("1.12.0", True, False), ("1.12.0rc1", False, False)],
)
def test_a_release_that_cant_run_the_command_is_named(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version: str,
    extra: bool,
    warned: bool,
) -> None:
    import agentprobe

    monkeypatch.setattr(agentprobe, "__version__", version)
    flags = ["--extra-tool-args", "thought"] if extra else []
    assert _init_main("my_app:chat", "q", *flags) == 0
    err = capsys.readouterr().err
    assert ("older than 1.12.0" in err) is warned, err


def test_files_outside_the_current_directory_are_written_and_named(
    project: Path, tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    test_path, wf_path = elsewhere / "t.py", elsewhere / "w.yml"
    code = _init_main(
        "my_app:chat", "q", "--test-path", str(test_path), "--workflow-path", str(wf_path)
    )
    assert code == 0 and test_path.is_file() and wf_path.is_file()
    assert str(test_path) in capsys.readouterr().out


def test_an_offline_hash_lookup_isnt_called_missing(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_init, "wheel_hash", lambda version: None)
    assert _init_main("my_app:chat", "q") == 0
    assert "could be looked up" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-tools", "-1"],
        ["--max-model-calls", "0"],
        ["--loop-cap", "0"],
        ["--timeout", "nan"],
        ["--slow-tool", "lookup=0"],
        ["--slow-tool", "lookup=200"],
        ["--include", "stuck", "--slow-tool", "lookup=1"],
        ["--overrides", "lookup=[]"],
        ["--tools-catch-errors", "lookup= "],
        ["--overrides", "lookup={}", "--overrides", "lookup={}"],
    ],
)
def test_bad_settings_stop_before_import_or_generation(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    from agentprobe import _cli

    monkeypatch.setattr(_init, "wheel_hash", lambda _: pytest.fail("unexpected lookup"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected child"))
    for command in (_init.main, _cli.main):
        assert command(["my_app:chat", "q", *flags]) == 2
        assert flags[0] in capsys.readouterr().err
    assert not (project / _init.TEST_PATH).exists()
    assert not (project / _init.WORKFLOW_PATH).exists()


def test_workflow_report_option_precedes_end_of_options(project: Path) -> None:
    import shlex

    from agentprobe import _cli

    assert _init_main("--overrides", 'a={"id": 7}', "--", "my_app:chat", "-5 apples") == 0
    steps = _workflow(project)["jobs"]["sweep"]["steps"]
    command = next(s["run"] for s in steps if s.get("name") == "Sweep")
    args = _cli.parser().parse_args(shlex.split(command)[4:])
    assert args.question == "-5 apples"
    assert args.json == "$RUNNER_TEMP/agentprobe-sweep.json"
    assert _cli._more_kwargs(args) == {"overrides": {"a": {"id": 7}}}


@pytest.mark.parametrize("value", ["119.99999", "0.0000123456789", "1234567.89"])
def test_timeout_round_trips_in_both_outputs(project: Path, value: str) -> None:
    import shlex

    assert _init_main("my_app:chat", "q", "--timeout", value) == 0
    source = (project / _init.TEST_PATH).read_text()
    argv = next(
        n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.List) and len(n.elts) > 3
    )
    steps = _workflow(project)["jobs"]["sweep"]["steps"]
    command = next(s["run"] for s in steps if s.get("name") == "Sweep")
    for tokens in ([ast.literal_eval(e) for e in argv.elts[1:]], shlex.split(command)):
        assert float(tokens[tokens.index("--timeout") + 1]) == float(value)


def test_supplementary_unicode_roundtrips_through_python_argv(project):
    question = "hello 🌍 𠀀"
    assert _init_main("demo:ask", question) == 0
    tree = ast.parse((project / _init.TEST_PATH).read_text(encoding="utf-8"))
    args = next(n for n in ast.walk(tree) if isinstance(n, ast.List))
    actual = ast.literal_eval(args.elts[-1])
    assert os.fsencode(actual) == os.fsencode(question)


@pytest.mark.parametrize("existing", [False, True])
def test_invalid_second_target_leaves_first_untouched(project, existing):
    target = project / "one.py"
    if existing:
        target.write_bytes(b"original")
    (project / "directory").mkdir()
    assert (
        _init_main(
            "demo:ask", "hello", "--force", "--test-path", "one.py", "--workflow-path", "directory"
        )
        == 2
    )
    assert target.read_bytes() == b"original" if existing else not target.exists()


def test_nested_output_paths_cannot_be_parents(project):
    assert _init_main("demo:ask", "hello", "--test-path", "one", "--workflow-path", "one/file") == 2
    assert not (project / "one").exists()


@pytest.mark.parametrize("existing", [False, True])
def test_second_publish_failure_restores_test(project, monkeypatch, existing):
    first = project / "one.py"
    if existing:
        first.write_bytes(b"original")
    second = project / "two.yml"
    original_link = os.link

    def fail_second(src, dst, *args, **kwargs):
        if Path(dst) == second:
            raise OSError("out of space")
        return original_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", fail_second)
    assert (
        _init_main(
            "demo:ask",
            "hello",
            "--force",
            "--test-path",
            first.name,
            "--workflow-path",
            second.name,
        )
        == 2
    )
    assert first.read_bytes() == b"original" if existing else not first.exists()
    assert not second.exists()


@pytest.mark.parametrize("name", ["ENOTSUP", "EINVAL"])  # EINVAL: exFAT on Windows
def test_init_works_where_the_file_system_has_no_hard_links(project, monkeypatch, name):
    import errno

    def no_links(src, dst, *args, **kwargs):
        raise OSError(getattr(errno, name), "no hard links here")

    monkeypatch.setattr(os, "link", no_links)
    assert _init_main("demo:ask", "hello") == 0
    assert "agentprobe" in (project / _init.TEST_PATH).read_text()
    assert _init_main("demo:ask", "bye", "--force") == 0
    assert '"bye"' in (project / _init.TEST_PATH).read_text()


@pytest.mark.parametrize("which", ["test", "workflow"])
def test_a_half_written_file_does_not_block_the_next_init(project, monkeypatch, which):
    import errno

    def no_links(src, dst, *args, **kwargs):
        raise OSError(errno.ENOTSUP, "no hard links here")

    test, workflow = project / "one.py", project / "two.yml"
    full = test if which == "test" else workflow
    original_open = Path.open

    class DiskFull:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def write(self, data):
            self.file.write(data[:5])
            raise OSError(errno.ENOSPC, "no space left")

    def open_(self, mode="r", *args, **kwargs):
        file = original_open(self, mode, *args, **kwargs)
        return DiskFull(file) if mode == "xb" and self == full else file

    monkeypatch.setattr(os, "link", no_links)
    args = ("demo:ask", "hi", "--test-path", test.name, "--workflow-path", workflow.name)
    with monkeypatch.context() as m:
        m.setattr(Path, "open", open_)
        assert _init_main(*args) == 2
    assert not test.exists()
    assert not workflow.exists()
    assert _init_main(*args) == 0
