"""The mutation tool must see subpackages and never confuse same-named files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mutation_test.py"
# More files than any test's coverage names, so no selection covers them all.
ALL_FILES = ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py", "tests/test_d.py", "tests/x.py"]


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("dobby_mutation_tool", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_a_mutant_gets_a_multiple_of_the_measured_suite_time_and_never_under_the_floor(tool) -> None:
    assert tool.mutant_timeout(60.0) == tool.SUITE_TIMEOUT_SECONDS
    assert tool.mutant_timeout(520.0) == tool.MUTANT_TIMEOUT_FACTOR * 520.0
    # Unmutated runs measure that time, so their own limit must be well past the floor.
    assert tool.BASELINE_TIMEOUT_SECONDS > tool.SUITE_TIMEOUT_SECONDS


def test_package_key_is_relative_to_the_package(tool, tmp_path: Path) -> None:
    nested = tool.PACKAGE_DIR / "backends" / "codex" / "events.py"

    assert tool.package_key(nested, tmp_path) == "backends/codex/events.py"
    assert tool.package_key(tmp_path / nested, tmp_path) == "backends/codex/events.py"
    assert tool.package_key(tool.PACKAGE_DIR / "events.py", tmp_path) == "events.py"
    assert tool.package_key(Path("scripts/events.py"), tmp_path) is None


def test_build_plan_keeps_same_named_files_apart(tool, tmp_path: Path) -> None:
    package = tmp_path / tool.PACKAGE_DIR
    _write(package, "events.py", "a = 1 == 2\n")
    _write(package, "backends/codex/events.py", "b = 1 < 2\n")
    _write(package, "backends/codex/__init__.py", "c = 1 == 2\n")

    plan, sources, selections = tool.build_plan(
        tmp_path,
        {"events.py": {1: {"tests/test_a.py"}}, "backends/codex/events.py": {1: {"tests/test_b.py"}}},
        None,
        ALL_FILES,
    )

    assert sorted((mutant.file, mutant.op) for mutant in plan) == [
        ("backends/codex/events.py", "Lt->LtE"),
        ("events.py", "Eq->NotEq"),
    ]
    assert set(sources) == {"events.py", "backends/codex/events.py"}
    assert {mutant.file: selections[mutant] for mutant in plan} == {
        "events.py": ("tests/test_a.py",),
        "backends/codex/events.py": ("tests/test_b.py",),
    }


def test_build_plan_limits_changed_lines_by_package_path(tool, tmp_path: Path) -> None:
    package = tmp_path / tool.PACKAGE_DIR
    _write(package, "events.py", "a = 1 == 2\n")
    _write(package, "backends/codex/events.py", "b = 1 < 2\n")
    coverers = {"events.py": {1: {"tests/test_a.py"}}, "backends/codex/events.py": {1: {"tests/test_a.py"}}}

    plan, _, _ = tool.build_plan(tmp_path, coverers, {"backends/codex/events.py": {1}}, ALL_FILES)

    assert [mutant.file for mutant in plan] == ["backends/codex/events.py"]


def test_a_wrapped_expression_is_executed_through_its_statements_first_line(tool, tmp_path: Path) -> None:
    # Coverage reports a multi-line statement only by its first line, so the
    # condition starting on line 2 is never reported itself.
    _write(tmp_path / tool.PACKAGE_DIR, "guards.py", "ok = (\n    a\n    and b\n)\n")
    coverers = {"guards.py": {1: {"tests/test_a.py"}, 3: {"tests/test_c.py"}, 9: {"tests/x.py"}}}

    plan, _, selections = tool.build_plan(tmp_path, coverers, None, ALL_FILES)

    assert [(mutant.line, mutant.op) for mutant in plan] == [(2, "And->Or")]
    # Every file that executed the statement or any line of the expression.
    assert selections[plan[0]] == ("tests/test_a.py", "tests/test_c.py")


def test_a_decorated_definition_is_reported_by_its_first_decorator(tool, tmp_path: Path) -> None:
    _write(
        tmp_path / tool.PACKAGE_DIR,
        "shapes.py",
        "@first\n@dataclass(\n    frozen=True,\n)\nclass Shape:\n    def area(self, flag=False):\n        return flag == 1\n",
    )
    # What coverage reports for an import that never calls area().
    coverers = {"shapes.py": {1: {"tests/test_a.py"}, 6: {"tests/test_a.py"}}}

    plan, _, _ = tool.build_plan(tmp_path, coverers, None, ALL_FILES)

    # The decorator argument runs with the class statement, reported as line
    # 1; the body's comparison never ran.
    assert sorted((mutant.line, mutant.op) for mutant in plan) == [(3, "True->False"), (6, "False->True")]


def test_a_parameter_default_selects_the_tests_that_ran_its_function(tool, tmp_path: Path) -> None:
    _write(
        tmp_path / tool.PACKAGE_DIR,
        "flags.py",
        "def outer(\n    flag=True,\n    other=(lambda inner=False: inner),\n):\n"
        "    '''Doc.'''\n    if flag:\n        return 1\n    return 2\n",
    )
    # Every file imports the module (line 1); only some call outer().
    coverers = {
        "flags.py": {
            1: {"tests/test_a.py", "tests/test_b.py", "tests/test_c.py"},
            6: {"tests/test_b.py"},
            8: {"tests/test_c.py"},
        }
    }

    plan, _, selections = tool.build_plan(tmp_path, coverers, None, ALL_FILES)

    by_op = {mutant.op: selections[mutant] for mutant in plan}
    assert by_op["True->False"] == ("tests/test_b.py", "tests/test_c.py")
    # A lambda's default is not narrowed to the enclosing function's body.
    assert by_op["False->True"] == ("tests/test_a.py", "tests/test_b.py", "tests/test_c.py")


def test_a_selection_of_every_test_file_runs_only_the_whole_suite(tool, tmp_path: Path) -> None:
    _write(tmp_path / tool.PACKAGE_DIR, "guards.py", "ok = a and b\n")

    plan, _, selections = tool.build_plan(
        tmp_path, {"guards.py": {1: {"tests/test_a.py", "tests/test_b.py"}}}, None, ["tests/test_a.py", "tests/test_b.py"]
    )

    assert selections[plan[0]] == ()


def test_a_site_whose_statement_never_ran_is_not_planned(tool, tmp_path: Path) -> None:
    _write(tmp_path / tool.PACKAGE_DIR, "guards.py", "if x:\n    ok = (\n        a\n        and b\n    )\n")

    plan, _, _ = tool.build_plan(tmp_path, {"guards.py": {1: {"tests/test_a.py"}}}, None, ALL_FILES)

    assert plan == []


class _OneTree:
    def __init__(self, path: Path) -> None:
        self.path = path

    def lease(self) -> Path:
        return self.path

    def release(self, _wt: Path) -> None:
        pass


SELECTED = ("tests/test_a.py",)
RECORDED = {"file": "guards.py", "line": 9, "op": "And->Or", "text": "a and b"}


@pytest.mark.parametrize(
    ("statuses", "recorded", "expected_runs", "expected_status", "expected_detail"),
    [
        # Killed by the files that execute it: the suite never runs.
        (["killed"], [], [SELECTED], "killed", "FAILED x"),
        # Those files pass, the suite kills it (a subprocess-only killer).
        (["survived", "killed"], [], [SELECTED, ()], "killed", "whole suite only: FAILED x"),
        # A new survivor is the suite passing twice.
        (["survived", "survived", "survived"], [], [SELECTED, (), ()], "survived", "SURVIVED"),
        (["survived", "survived", "killed"], [], [SELECTED, (), ()], "killed", "flaky: survived once, then killed"),
        # One the baseline records is not rerun, wherever it now sits.
        (["survived", "survived"], [RECORDED], [SELECTED, ()], "survived", "SURVIVED"),
        # Each recorded entry excuses one survivor.
        (["survived", "survived"], [{**RECORDED, "op": "Or->And"}], [SELECTED, (), ()], "survived", "SURVIVED"),
    ],
)
def test_run_mutant_tries_the_selected_files_before_the_whole_suite(
    tool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    statuses,
    recorded,
    expected_runs,
    expected_status,
    expected_detail,
) -> None:
    runs: list[tuple[str, ...]] = []
    outcomes = iter([*statuses, "survived"])

    def execute(_wt, mutant, _pristine, test_files=()):  # type: ignore[no-untyped-def]
        runs.append(test_files)
        status = next(outcomes)
        detail = {"killed": "FAILED x", "survived": "SURVIVED"}[status]
        return {"file": mutant.file, "status": status, "detail": detail}

    monkeypatch.setattr(tool, "_execute_mutant", execute)
    mutant = tool.Mutant(file="guards.py", index=0, line=1, op="And->Or", text="a and b")

    result = tool.run_mutant(_OneTree(tmp_path), mutant, "", SELECTED, tool.KnownSurvivors(recorded))

    assert runs == expected_runs
    assert (result["status"], result["detail"]) == (expected_status, expected_detail)
    assert isinstance(result["seconds"], float)


def test_a_recorded_survivor_excuses_only_one_matching_mutant(tool) -> None:
    known = tool.KnownSurvivors([RECORDED])
    mutant = tool.Mutant(file="guards.py", index=0, line=1, op="And->Or", text="a and b")

    assert [known.claim(mutant), known.claim(mutant)] == [True, False]


def test_known_survivors_load_tolerates_a_missing_or_broken_baseline(tool, tmp_path: Path) -> None:
    mutant = tool.Mutant(file="guards.py", index=0, line=1, op="And->Or", text="a and b")
    broken = tmp_path / "broken.json"
    broken.write_text('{"survivors": 3}')
    recorded = tmp_path / "baseline.json"
    recorded.write_text(json.dumps({"survivors": [RECORDED]}))

    assert not tool.KnownSurvivors.load(tmp_path / "missing.json").claim(mutant)
    assert not tool.KnownSurvivors.load(broken).claim(mutant)
    assert tool.KnownSurvivors.load(recorded).claim(mutant)


def test_run_mutant_without_selected_files_runs_the_whole_suite(
    tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[tuple[str, ...]] = []

    def execute(_wt, mutant, _pristine, test_files=()):  # type: ignore[no-untyped-def]
        runs.append(test_files)
        return {"file": mutant.file, "status": "killed", "detail": "FAILED x"}

    monkeypatch.setattr(tool, "_execute_mutant", execute)
    mutant = tool.Mutant(file="guards.py", index=0, line=1, op="And->Or", text="a and b")

    result = tool.run_mutant(_OneTree(tmp_path), mutant, "", (), tool.KnownSurvivors([]))

    assert (result["status"], result["detail"]) == ("killed", "FAILED x")
    assert runs == [()]


@pytest.mark.parametrize("text", ["0/3", "4/3", "1", "a/b", "1/3/"])
def test_a_shard_must_name_one_of_its_parts(tool, text: str) -> None:
    with pytest.raises(tool.argparse.ArgumentTypeError):
        tool._shard(text)


def test_a_shard_is_parsed_as_part_and_count(tool) -> None:
    assert tool._shard("2/6") == (2, 6)


def test_one_shard_cannot_record_the_baseline(tool, capsys: pytest.CaptureFixture[str]) -> None:
    args = tool.argparse.Namespace(update_baseline=True, since=None, shard=(1, 2))

    assert tool.cmd_sweep(args) == 2
    assert "refusing to record one --shard" in capsys.readouterr().err


_HOSTILE_GIT_CONFIG = [
    ("diff.noprefix", "true"),
    ("diff.srcPrefix", "x/"),
    ("diff.dstPrefix", "y/"),
    ("diff.mnemonicPrefix", "true"),
    ("color.diff", "always"),
    ("status.showUntrackedFiles", "no"),
]


def _hostile_git_config(monkeypatch: pytest.MonkeyPatch, *extra: tuple[str, str]) -> None:
    """The user's git settings that change porcelain output, as if from their config."""
    settings = [*_HOSTILE_GIT_CONFIG, *extra]
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(settings)))
    for index, (key, value) in enumerate(settings):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{index}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{index}", value)


@pytest.mark.parametrize("hostile_config", [False, True])
def test_changed_lines_reports_nested_files(
    tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hostile_config: bool
) -> None:
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@localhost"]
        done = subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    git("init", "-q")
    package = tmp_path / tool.PACKAGE_DIR
    _write(package, "backends/codex/events.py", "a = 1\n")
    git("add", "-A")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    _write(package, "backends/codex/events.py", "a = 1\nb = 2\n")
    git("add", "-A")
    git("commit", "-qm", "change")
    monkeypatch.setattr(tool, "REPO", tmp_path)
    if hostile_config:
        _hostile_git_config(monkeypatch)

    assert tool.changed_lines(base, git("rev-parse", "HEAD")) == {"backends/codex/events.py": {2}}


def test_a_tree_changed_only_by_new_files_is_snapshotted_whatever_git_shows(
    tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@localhost"]
        done = subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    git("init", "-q")
    _write(tmp_path, "a.py", "a = 1\n")
    git("add", "-A")
    git("commit", "-qm", "base")
    _write(tmp_path / tool.PACKAGE_DIR, "new.py", "b = 2\n")
    monkeypatch.setattr(tool, "REPO", tmp_path)
    global_excludes = tmp_path / "global-excludes"
    global_excludes.write_text("new.py\n", encoding="utf-8")
    _hostile_git_config(monkeypatch, ("core.excludesFile", str(global_excludes)))
    workdir = tmp_path / "work"
    workdir.mkdir()

    snapshot = tool.snapshot_tree(workdir)

    assert snapshot != git("rev-parse", "HEAD")
    assert "new.py" in git("ls-tree", "-r", "--name-only", snapshot)
