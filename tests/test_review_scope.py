"""A review with base: resolving its commits, listing its change, and the scope file every reviewer reads.

Everything here runs real git in a test-owned repository with an isolated
config. The helper functions are exercised in-process;
``capture_review_scope_with_deadline`` is checked against
the real helper process too.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import time

import pytest

from dobby_subagent_mcp import review_scope as rs
from dobby_subagent_mcp.errors import InvocationValidationError, RunnerError
from dobby_subagent_mcp.models import ReviewScope


@pytest.fixture(autouse=True)
def _isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The user's own global or system git config must not change what git prints here.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "global.gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("GIT_EXTERNAL_DIFF", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-qm", "base")
    return repo.resolve()


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").strip()


# ------------------------------------------------------------ resolve_review_scope


@pytest.mark.parametrize("item", ["..", "../x", "a/../../x", "/elsewhere/a.py", "/repo/../x"])
def test_files_outside_the_root_are_refused_with_base(item: str) -> None:
    with pytest.raises(InvocationValidationError, match=f"With base, files must name paths inside repo_root: {item}"):
        rs._scope_paths(Path("/repo"), ["ok.py", item])


# ------------------------------------------------------------ choosing patches


def _listed(*paths: bytes) -> list[rs._Listed]:
    return [rs._Listed("M", path, None) for path in paths]


@pytest.mark.parametrize(
    ("read_cut", "reason"),
    [
        (True, "Dobby stopped reading the diff at 8 MiB before its patch"),
        (False, "Dobby could not match its patch to the file"),
    ],
)
def test_a_file_with_no_patch_says_why(read_cut: bool, reason: str) -> None:
    selected, omitted = rs._select_patches(
        _listed(b"a", b"b"), {b"a": b"patch"}, read_cut=read_cut, file_cap=10, total_cap=10
    )

    assert (selected, omitted) == ([b"patch"], [(b"b", reason)])


# ------------------------------------------------------------ parsing the patch


@pytest.mark.parametrize(
    ("section", "path"),
    [
        (b"diff --git a/x.py b/x.py\nindex 1..2\n", b"x.py"),
        (b"diff --git a/a b b/a b\n", b"a b"),
        (b"diff --git a/a b/a b b/a b/a b\n", b"a b/a b"),
        (b'diff --git "a/quo\\"te" "b/quo\\"te"\n', b'quo"te'),
        (b'diff --git "a/\\303\\251.txt" "b/\\303\\251.txt"\n', "é.txt".encode()),
        (b"diff --git a/old b/new name\nsimilarity index 90%\nrename from old\nrename to new name\n", b"new name"),
        (b'diff --git a/old "b/n\\303\\251"\nrename from old\nrename to "n\\303\\251"\n', "né".encode()),
        (b"diff --git a/x b/x", b"x"),
    ],
)
def test_a_section_names_the_path_it_changes(section: bytes, path: bytes) -> None:
    assert rs._section_path(section) == path


@pytest.mark.parametrize(
    "section",
    [
        b"index 1..2\n",
        b"diff --git a/x b/y\n",
        b"diff --git a/xy b/x\n",
        b"diff --git a/ b/\n",
        b"diff --git x\n",
        b"diff --git c/x d/x\n",
        b'diff --git "a/x" "b/y"\n',
        b'diff --git "a/x""b/x"\n',
        b'diff --git "a/x"_b/x\n',
        b'diff --git "c/x" "b/x"\n',
        b'diff --git "a/x" "b/x" extra\n',
        b'diff --git "a/x\n',
        b"diff --git a/o b/n\nrename to \n",
        b'diff --git a/o b/n\nrename to "n\n',
        b'diff --git a/o b/n\nrename to "n" more\n',
    ],
)
def test_a_section_that_cannot_be_parsed_names_no_path(section: bytes) -> None:
    assert rs._section_path(section) is None


# ------------------------------------------------------------ the helper process


def test_the_helper_main_prints_one_line_for_a_runner_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dobby_subagent_mcp import review_scope_worker

    repo = _repo(tmp_path)

    assert review_scope_worker.main(["--repo-root", str(repo), "--merge-base", "nope"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "The merge base must be a full commit id, not 'nope'\n"

    assert review_scope_worker.main(["--repo-root", str(repo), "--merge-base", _head(repo), "--path=base.txt"]) == 0
    assert rs.CollectedScope.model_validate_json(capsys.readouterr().out) == rs.CollectedScope()


@pytest.mark.parametrize("module", ["json.py", "dobby_subagent_mcp/__init__.py"])
async def test_the_scope_helper_never_imports_a_module_planted_in_the_repository(tmp_path: Path, module: str) -> None:
    """With -m from the repository, Python would import these from it: the worker's code, unsandboxed."""
    repo = _repo(tmp_path)
    marker = tmp_path / "planted-code-ran"
    planted = repo / module
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    head = _head(repo)
    scope = ReviewScope(base="main", base_commit=head, merge_base=head, head_commit=head, paths=[])

    collected = await rs.capture_review_scope_with_deadline(repo, scope, time.monotonic() + 60)

    assert not marker.exists()
    assert collected.untracked


# ------------------------------------------------------------ finishing the scope


def _collected(tracked: int = 0, untracked: int = 0, **extra) -> rs.CollectedScope:
    return rs.CollectedScope(
        entries=[rs.ScopeEntry(status="M", path=f"t{index}") for index in range(tracked)],
        untracked=[f"u{index}" for index in range(untracked)],
        **extra,
    )


@pytest.mark.parametrize(("paths", "under"), [([], ""), (["src"], " under files")])
def test_too_many_files_is_an_error_naming_the_count(paths: list[str], under: str) -> None:
    scope = ReviewScope(base="main", base_commit="b" * 40, merge_base="m" * 40, head_commit="h" * 40, paths=paths)

    with pytest.raises(RunnerError) as counted:
        rs.finish_review_scope(scope, _collected(3, 1, too_many=True))
    with pytest.raises(RunnerError) as cut:
        rs.finish_review_scope(scope, _collected(1, 0, too_many=True, listing_cut=True))

    assert str(counted.value) == (
        f"The change from {'m' * 40} to the working tree touches 4 files (3 tracked, 1 untracked){under}, more than "
        "the 1000 a review with base covers; narrow it with files."
    )
    assert str(cut.value) == (
        f"The change from {'m' * 40} to the working tree touches more than 1000 files{under}, more than a review "
        "with base covers; narrow it with files."
    )
