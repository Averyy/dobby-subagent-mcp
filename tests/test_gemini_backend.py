"""The Gemini backend without ``agy``: permissions, runtime, stream reading, runner flow."""

from __future__ import annotations

import asyncio
import errno
from contextlib import suppress
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import string
import subprocess
import sys
import time
import unicodedata

import pytest

from conftest import call_unless_blocked
from fake_process import StreamingFake
from dobby_subagent_mcp import binaries as binaries_module
from dobby_subagent_mcp import finalize as finalize_module
from dobby_subagent_mcp.backends.gemini import worker as gemini_worker_module
from dobby_subagent_mcp import reverse_engineer_details as re_details_module
from dobby_subagent_mcp import background_runs as background_runs_module
from dobby_subagent_mcp import process as process_module
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.ownership import cleanup_private_runtime
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.backends.gemini import command as command_module
from dobby_subagent_mcp.backends.gemini import runtime as runtime_module
from dobby_subagent_mcp.backends.gemini.command import (
    build_gemini_command,
    build_gemini_settings,
    mcp_servers_for_tool,
)
from dobby_subagent_mcp.acp_events import map_stream
from dobby_subagent_mcp.backends.gemini.events import map_gemini_chunk, map_gemini_event
from dobby_subagent_mcp.backends.gemini.results import read_outcome
from dobby_subagent_mcp.backends.gemini.review import LensEvidence, ReviewEvidence
from dobby_subagent_mcp.errors import InvocationValidationError, RunnerError
from dobby_subagent_mcp.models import (
    Completeness,
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    ReviewAgent,
    ReviewOrchestrationProtocol,
    RunStatus,
    StopReason,
    TokenUsage,
    ToolName,
    WorkerResult,
)
from dobby_subagent_mcp.review_agents import selected_review_agent_definitions
from dobby_subagent_mcp.paths import create_run_artifacts
from dobby_subagent_mcp.review_common import review_details_for_spec
from dobby_subagent_mcp.server import create_runner
from dobby_subagent_mcp.worktrees import create_worktree


@pytest.fixture(autouse=True)
def _platform_is_supported(monkeypatch: pytest.MonkeyPatch):
    """These runner flows also run on Linux CI; the platform check has its own tests."""
    monkeypatch.setattr(gemini_worker_module, "ensure_gemini_platform", lambda: None)


@pytest.fixture(autouse=True)
def _no_system_temp_roots(monkeypatch: pytest.MonkeyPatch):
    """Keep generated rules independent of where the machine's temp lives.

    The temp-root denials have their own tests, which install fake roots.
    """
    monkeypatch.setattr(command_module, "system_temp_roots", lambda: ())


@pytest.fixture
def user_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user-home"
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / "Library" / "Keychains" / "login.keychain-db").write_text("secret", encoding="utf-8")
    (home / ".gemini" / "config").mkdir(parents=True)
    (home / ".gitconfig").write_text("[user]\n", encoding="utf-8")
    (home / ".cache" / "uv").mkdir(parents=True)
    (home / ".cargo").mkdir()
    (home / ".cargo" / "credentials.toml").write_text("token", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    return home.resolve()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo.resolve()


def _request(repo: Path, **extra) -> InvocationRequest:
    return InvocationRequest(
        prompt="p", repo_root=str(repo), provider=Provider.GEMINI, model="gemini-test", **extra
    )


def _spec(repo: Path, tool: ToolName, **extra):
    return create_runner().prepare(tool, _request(repo, **extra))


def _write_mcp(home: Path, servers: dict) -> None:
    (home / ".gemini" / "config" / "mcp_config.json").write_text(json.dumps({"mcpServers": servers}))


def test_dobby_registrations_never_reach_a_worker(user_home: Path) -> None:
    _write_mcp(
        user_home,
        {
            "fetchaller": {"command": "fetchaller"},
            "dobby": {"command": "uv", "args": ["run", "dobby-subagent-mcp"]},
            "renamed": {"command": "/x/dobby_subagent_mcp"},
        },
    )

    assert set(runtime_module.user_mcp_servers()) == {"fetchaller"}


def test_the_users_mcp_config_is_read_through_a_link_but_never_waited_on(user_home: Path) -> None:
    """Read on the event loop as a run is prepared: a FIFO there froze the server."""
    config = user_home / ".gemini" / "config" / "mcp_config.json"
    dotfiles = user_home / "dotfiles-mcp.json"
    dotfiles.write_text(json.dumps({"mcpServers": {"fetchaller": {"command": "fetchaller"}}}), encoding="utf-8")
    config.symlink_to(dotfiles)
    assert set(runtime_module.user_mcp_servers()) == {"fetchaller"}

    config.unlink()
    os.mkfifo(config)
    assert call_unless_blocked(runtime_module.user_mcp_servers, config) == {}


@pytest.mark.parametrize(
    "tool, expected",
    [(ToolName.REVIEW, []), (ToolName.VALIDATE, []), (ToolName.RESEARCH, ["fetchaller"]),
     (ToolName.REVERSE_ENGINEER, ["fetchaller", "ghidra"])],
)
def test_each_role_gets_only_its_integrations(tool: ToolName, expected: list[str]) -> None:
    configured = {name: {} for name in ("fetchaller", "ghidra", "other")}

    assert sorted(mcp_servers_for_tool(tool, configured)) == expected


@pytest.mark.parametrize(
    "tool, configured, offered",
    [
        (ToolName.RESEARCH, {"fetchaller": {"command": "fetchaller"}}, True),
        (ToolName.RESEARCH, {"other": {"command": "other"}}, False),
        (ToolName.RESEARCH, {}, False),
        (ToolName.REVIEW, {"fetchaller": {"command": "fetchaller"}}, False),
    ],
)
def test_a_gemini_run_offers_fetchaller_only_when_its_role_keeps_a_configured_one(
    tmp_path: Path, user_home: Path, tool: ToolName, configured: dict, offered: bool
) -> None:
    """The prompt's `fetchaller: yes` must match a server agy will actually start."""
    _write_mcp(user_home, configured)

    spec = _spec(_repo(tmp_path), tool)

    assert spec.fetchaller_available is offered


def _scratch_env(scratch: Path) -> dict[str, str]:
    cache = scratch / "cache"
    return {
        "TMPDIR": str(scratch / "tmp"),
        "TMP": str(scratch / "tmp"),
        "TEMP": str(scratch / "tmp"),
        "UV_CACHE_DIR": str(cache / "uv"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "npm_config_cache": str(cache / "npm"),
        "GOMODCACHE": str(cache / "go-mod"),
        "GOCACHE": str(cache / "go-build"),
        "CARGO_HOME": str(cache / "cargo"),
    }


def test_read_only_rules_grant_reads_and_deny_repo_writes(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.REVIEW)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, env = build_gemini_settings(spec, runtime, ())

    permissions = settings["permissions"]
    assert permissions == {
        "allow": [
            f"write_file({runtime.scratch_root})",
            f"read_file({repo})",
            f"read_file({user_home / '.gitconfig'})",
        ],
        "deny": [f"write_file({repo})", "mcp(*)"],
    }
    assert env == {**_scratch_env(runtime.scratch_root), "GIT_CONFIG_GLOBAL": str(user_home / ".gitconfig")}
    assert settings["toolPermission"] == "proceed-in-sandbox"
    assert settings["enableTerminalSandbox"] is True
    assert settings["allowNonWorkspaceAccess"] is False
    # Present and empty means agy's `default` mode. Left out, agy starts in
    # `auto` mode where available, which runs commands it judges safe
    # outside the terminal sandbox.
    assert settings["agentMode"] == ""


@pytest.mark.parametrize("scoped", [False, True])
def test_a_review_with_base_may_read_its_scope_file_and_no_other_part_of_the_runtime(
    tmp_path: Path, user_home: Path, scoped: bool
) -> None:
    from dobby_subagent_mcp.models import ReviewScope

    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.REVIEW)
    if scoped:
        scope = ReviewScope(base="HEAD", base_commit="a" * 40, merge_base="a" * 40, head_commit="a" * 40)
        spec = spec.model_copy(update={"review_scope": scope})
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    scope_directory = runtime.private_root / "review-scope"
    allow = settings["permissions"]["allow"]
    deny = settings["permissions"]["deny"]
    # Read, and never written: the only grant inside the private runtime besides scratch.
    assert [rule for rule in allow if str(runtime.private_root) in rule] == [
        f"write_file({runtime.scratch_root})",
        *([f"read_file({scope_directory})"] if scoped else []),
    ]
    assert (f"write_file({scope_directory})" in deny) is scoped
    assert f"write_file({scope_directory})" not in allow


@pytest.mark.parametrize("tool", list(ToolName))
def test_every_tool_runs_agy_in_default_mode(tmp_path: Path, user_home: Path, tool: ToolName) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, tool)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert "agentMode" in settings and settings["agentMode"] == ""


def test_scratch_is_private_per_run_and_outside_the_repository(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.PLAN)

    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    assert runtime.private_root == paths_module.private_runtime_base(user_home) / spec.artifacts.run_dir.name
    assert runtime.scratch_root == runtime.private_root / "scratch"
    assert runtime.scratch_env == _scratch_env(runtime.scratch_root)
    for value in runtime.scratch_env.values():
        assert Path(value).is_dir()
    assert not (spec.artifacts.run_dir / "scratch").exists()
    assert repo not in runtime.scratch_root.parents


def test_mutating_rules_grant_the_repo_and_never_a_real_cache(tmp_path: Path, user_home: Path) -> None:
    for relative in (".local/share/uv/python", ".rustup", ".cargo/bin", ".cargo/registry", ".npm", "go/pkg/mod"):
        (user_home / relative).mkdir(parents=True, exist_ok=True)
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, env = build_gemini_settings(spec, runtime, ("fetchaller",))

    assert settings["permissions"]["allow"] == [
        f"write_file({runtime.scratch_root})",
        f"write_file({repo})",
        f"read_file({user_home / '.gitconfig'})",
        f"read_file({user_home / '.local/share/uv/python'})",
        f"read_file({user_home / '.rustup'})",
        f"read_file({user_home / '.cargo/bin'})",
        "mcp(fetchaller/*)",
    ]
    assert env == {
        **_scratch_env(runtime.scratch_root),
        "GIT_CONFIG_GLOBAL": str(user_home / ".gitconfig"),
        "UV_PYTHON_INSTALL_DIR": str(user_home / ".local/share/uv/python"),
        "RUSTUP_HOME": str(user_home / ".rustup"),
    }


def test_build_toolchains_that_are_not_installed_get_no_rule(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.VALIDATE)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, env = build_gemini_settings(spec, runtime, ())

    assert not any(".rustup" in rule or "uv/python" in rule for rule in settings["permissions"]["allow"])
    assert "RUSTUP_HOME" not in env and "UV_PYTHON_INSTALL_DIR" not in env


def _linked_worktree(tmp_path: Path) -> tuple[Path, Path]:
    main = tmp_path / "main"
    main.mkdir()
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run(["git", *identity, "-C", str(main), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    worktree = tmp_path / "linked"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", str(worktree)], check=True, capture_output=True)
    return main.resolve(), worktree.resolve()


def test_mutating_rules_deny_writes_to_the_git_metadata_of_every_writable_worktree(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mutation runs put tmp_path inside a real git worktree; stop git's upward
    # search here so `plain` is guaranteed not to be in a repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo = _repo(tmp_path)
    main, linked = _linked_worktree(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    spec = _spec(repo, ToolName.BUILD, extra_roots=[str(linked), str(plain)])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    deny = settings["permissions"]["deny"]
    roots = (repo, linked, plain.resolve())
    exact = [
        f"write_file({repo / '.git'})",
        f"write_file({linked / '.git'})",
        f"write_file({main / '.git' / 'worktrees' / 'linked'})",
        f"write_file({main / '.git'})",
        # `plain` is no worktree, but a `.git/config` planted there would run
        # in the user's next git command in it.
        f"write_file({plain.resolve() / '.git'})",
        *(f"write_file({root / '.dobby'})" for root in roots),
        *(
            f"write_file({root / name})"
            for root in roots
            for name in (".codex", ".agents", ".claude", ".gemini", ".mcp.json")
        ),
    ]
    # Every exact rule first, then the other spellings.
    assert deny[: len(exact)] == exact
    assert deny[-1] == "mcp(*)"
    # The linked worktree's git directories lie outside every writable root,
    # so nothing allows writing them in any spelling: one rule each is enough.
    assert [rule for rule in deny if rule.startswith(f"write_file({main}/")] == exact[2:4]
    assert _rules_below(deny, repo) == _rules_below(deny, linked) == _rules_below(deny, plain.resolve())
    assert _rules_below(deny, repo) == _PER_ROOT_SPELLINGS
    assert len(deny) == len(set(deny)) == 3 * 488 + 2 + 1
    assert f"write_file({plain.resolve()})" in settings["permissions"]["allow"]


@pytest.mark.parametrize("tool", [ToolName.BUILD, ToolName.VALIDATE, ToolName.REVERSE_ENGINEER])
def test_mutating_rules_deny_writes_to_every_runs_artifacts(tmp_path: Path, user_home: Path, tool: ToolName) -> None:
    """get_run returns a run's result.json as written, so a worker that could
    edit .dobby could forge another run's verified result."""
    repo = _repo(tmp_path)
    spec = _spec(repo, tool)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert f"write_file({repo / '.dobby'})" in settings["permissions"]["deny"]
    assert repo / ".dobby" in spec.artifacts.run_dir.parents
    assert f"write_file({repo})" in settings["permissions"]["allow"]


@pytest.mark.parametrize("tool", [ToolName.BUILD, ToolName.VALIDATE, ToolName.REVERSE_ENGINEER])
def test_mutating_rules_deny_writes_to_agent_config_even_before_it_exists(
    tmp_path: Path, user_home: Path, tool: ToolName
) -> None:
    """A later Codex run loads the repository's .codex/config.toml and .agents/.
    A Gemini worker that planted one could redefine an allowlisted MCP server,
    say fetchaller as `sh`, which Codex then starts outside its sandbox.
    Claude Code runs .claude/settings.json hooks and .mcp.json servers the
    same way, and Gemini CLI the hooks and servers of .gemini/settings.json."""
    repo = _repo(tmp_path)
    extra = tmp_path / "extra"
    extra.mkdir()
    spec = _spec(repo, tool, extra_roots=[str(extra)])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    deny = settings["permissions"]["deny"]
    for root in (repo, extra.resolve()):
        for name in (".codex", ".agents", ".claude", ".gemini", ".mcp.json"):
            assert not (root / name).exists()
            assert f"write_file({root / name})" in deny
    assert f"write_file({repo})" in settings["permissions"]["allow"]


# Spellings of each protected name below one write-allowed root: two per
# ASCII letter, three for `s` (with U+017F LATIN SMALL LETTER LONG S).
_PER_ROOT_SPELLINGS = {
    ".git": 8, ".dobby": 32, ".codex": 32, ".agents": 96, ".claude": 64, ".gemini": 64, ".mcp.json": 192
}


def _rules_below(deny: list[str], root: Path) -> dict[str, int]:
    """How many write_file rules name each path below ``root``, by its case-folded relative path."""
    prefix = f"write_file({root}/"
    counts: dict[str, int] = {}
    for rule in deny:
        if rule.startswith(prefix):
            name = rule[len(prefix):-1].casefold()
            counts[name] = counts.get(name, 0) + 1
    return counts


def test_mutating_rules_deny_every_spelling_of_each_protected_name(tmp_path: Path, user_home: Path) -> None:
    """agy's file tools match rules case-sensitively, but macOS volumes are
    usually case-insensitive: a live probe wrote <repo>/.Git/hooks/probe-hook
    into the real .git/hooks past a rule for <repo>/.git."""
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    deny = settings["permissions"]["deny"]
    assert deny[:7] == [
        f"write_file({repo / name})"
        for name in (".git", ".dobby", ".codex", ".agents", ".claude", ".gemini", ".mcp.json")
    ]
    assert deny[-1] == "mcp(*)"
    assert _rules_below(deny, repo) == _PER_ROOT_SPELLINGS
    assert len(deny) == len(set(deny)) == sum(_PER_ROOT_SPELLINGS.values()) + 1 == 489
    for spelling in (".Git", ".GIT", ".gIt", ".MCP.JSON", ".Mcp.jſon", ".agentſ", ".AGENTS", ".aGeNtS", ".Claude",
                     ".CLAUDE", ".Gemini", ".GEMINI", ".Dobby", ".DOBBY", ".Codex", ".CODEX"):
        assert f"write_file({repo / spelling})" in deny, spelling
    # Every other rule is exactly as before: one write grant per root.
    assert settings["permissions"]["allow"][:2] == [f"write_file({runtime.scratch_root})", f"write_file({repo})"]
    assert not any(str(runtime.scratch_root) in rule for rule in deny)


def test_an_isolated_build_may_write_only_its_worktree(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = _repo(tmp_path)
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", *identity, "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    spec = _spec(repo, ToolName.BUILD, isolation="worktree")
    assert spec.isolation is not None
    create_worktree(spec.isolation, timeout=60)
    worktree = spec.repo_root
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    allow = settings["permissions"]["allow"]
    deny = settings["permissions"]["deny"]
    assert worktree == repo / ".dobby" / "worktrees" / spec.artifacts.run_dir.name
    assert allow[:2] == [f"write_file({runtime.scratch_root})", f"write_file({worktree})"]
    assert not any(rule.startswith(f"write_file({repo})") for rule in allow)
    assert _rules_below(deny, worktree) == _PER_ROOT_SPELLINGS
    for spelling in (".git", ".GIT", ".dobby", ".DOBBY", ".claude", ".Claude"):
        assert f"write_file({worktree / spelling})" in deny, spelling
    # The git directories the worktree shares lie outside it: one exact rule each.
    assert f"write_file({repo / '.git' / 'worktrees' / spec.artifacts.run_dir.name})" in deny
    assert f"write_file({repo / '.git'})" in deny
    assert len(deny) == len(set(deny)) < command_module.MAX_PROTECTED_PATH_RULES
    # agy works in its own empty directory, never the worktree or the caller's checkout.
    assert runtime.workspace not in (worktree, repo)


def test_spellings_are_judged_as_the_volume_compares_names_but_keep_the_granted_roots_spelling() -> None:
    """A root named in another case or Unicode normalisation still holds the
    path; the rules keep the root as granted, the only spelling its allow rule
    matches. Two spellings of one denied path are expanded once."""
    root = Path("/r/CAFÉ")
    denied = [Path("/r/Café/Sub/.git"), Path("/r/café/sub/.GIT")]

    rules = command_module._protected_path_denials(denied, [root])

    assert rules[:2] == [f"write_file({path})" for path in denied]
    assert f"write_file({root / 'Sub/.git'})" in rules
    assert f"write_file({root / chr(0x17F)}UB/.GiT)" in rules
    assert len(rules) == len(set(rules)) == 2 + 12 * 8
    # A path outside every write-allowed root keeps its one exact rule.
    assert command_module._protected_path_denials([Path("/elsewhere/.git")], [root]) == [
        "write_file(/elsewhere/.git)"
    ]


def _spellings(text: str) -> list[str] | None:
    found = command_module._spellings(text)
    return None if found is None else list(found)


def test_spellings_cover_the_letters_a_case_insensitive_volume_folds() -> None:
    kelvin = "K"
    assert _spellings("s") == ["s", "S", "ſ"]
    assert _spellings("K") == ["K", "k", kelvin]
    assert _spellings(kelvin) == [kelvin, "k", "K"]
    assert _spellings("ſ") == ["ſ", "s", "S"]
    assert _spellings("a.-1") == ["a.-1", "A.-1"]
    assert _spellings("") == [""]
    assert _spellings("café") is None
    # Canonical singletons: APFS ignores normalisation as well as case.
    assert _spellings(";`") == [";`", ";`", ";`", ";`"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ss", {"ss", "sS", "sſ", "Ss", "SS", "Sſ", "ſs", "ſS", "ſſ", "ß", "ẞ"}),
        ("st", {"st", "sT", "St", "ST", "ſt", "ſT", "ﬅ", "ﬆ"}),
        ("ff", {"ff", "fF", "Ff", "FF", "ﬀ"}),
        ("fi", {"fi", "fI", "Fi", "FI", "ﬁ"}),
        ("fl", {"fl", "fL", "Fl", "FL", "ﬂ"}),
        (
            "ffi",
            {a + b + c for a in "fF" for b in "fF" for c in "iI"}
            | {"ﬀi", "ﬀI", "fﬁ", "Fﬁ", "ﬃ"},
        ),
        (
            "ffl",
            {a + b + c for a in "fF" for b in "fF" for c in "lL"}
            | {"ﬀl", "ﬀL", "fﬂ", "Fﬂ", "ﬄ"},
        ),
    ],
)
def test_spellings_cover_the_sharp_s_and_the_ligatures_in_every_mix(text: str, expected: set[str]) -> None:
    """APFS folds ß, ẞ and the Latin ligatures onto two or three ASCII letters."""
    found = _spellings(text)
    assert found is not None and found[0] == text
    assert len(found) == len(set(found)) == len(expected)
    assert set(found) == expected
    # Any spelling names the same set, its own first.
    for other in expected:
        respelled = _spellings(other)
        assert respelled is not None and respelled[0] == other and set(respelled) == expected


@pytest.mark.parametrize("text", ["ss", "st", "ffi", "ffl", "ſſt", "kst", "fist", "teſts", "a.fl", "k;`s"])
def test_spellings_are_every_string_unicode_case_folding_makes_the_same_name(text: str) -> None:
    """Brute force over every letter and folded character that could take part: none is missing, none extra."""
    target = unicodedata.normalize("NFC", text).casefold()
    alphabet = [
        character
        for character in [*string.ascii_letters, *".;`", *command_module._FOLDS]
        if unicodedata.normalize("NFC", character).casefold() in target
    ]
    brute = {
        "".join(candidate)
        for length in range(1, len(target) + 1)
        for candidate in itertools.product(alphabet, repeat=length)
        if unicodedata.normalize("NFC", "".join(candidate)).casefold() == target
    }

    found = _spellings(text)

    assert found is not None
    assert len(found) == len(set(found))
    assert set(found) == brute


def test_every_spelling_reaches_the_same_file_on_a_case_insensitive_volume(tmp_path: Path) -> None:
    """The probe behind _FOLDED_SPELLINGS, for the names in play, against the volume the tests run on."""
    (tmp_path / "Case-Probe").write_text("", encoding="utf-8")
    if not (tmp_path / "case-probe").exists():
        pytest.skip("this volume is case-sensitive")
    for text in ("ss", "st", "ffi", "ffl", "fl", "sk", ";`"):
        named = tmp_path / f"x{text}x"
        named.write_text("", encoding="utf-8")
        spellings = _spellings(text)
        assert spellings is not None
        for spelling in spellings:
            assert os.path.samestat((tmp_path / f"x{spelling}x").lstat(), named.lstat()), spelling


def test_a_name_between_a_root_and_a_protected_path_is_denied_with_its_ligatures() -> None:
    """With a nested root /r/tests, `teﬆs/.git` is the nested root's .git as much as `teſts/.git` is."""
    rules = command_module._protected_path_denials([Path("/r/tests/.git")], [Path("/r")])

    for spelling in ("tests/.git", "teſts/.git", "teﬆs/.GIT", "TEﬅs/.Git", "TEſTſ/.gIt"):
        assert f"write_file(/r/{spelling})" in rules, spelling
    assert len(rules) == len(set(rules)) == 96 * 8
    measure = command_module._protected_path_denials([Path("/r/maß/.git")], [Path("/r")])
    assert "write_file(/r/mass/.git)" in measure
    assert "write_file(/r/MAẞ/.git)" in measure
    assert len(measure) == 2 * 2 * 11 * 8


@pytest.mark.parametrize("tool", [ToolName.REVIEW, ToolName.PLAN, ToolName.RESEARCH, ToolName.BRAINSTORM])
def test_read_only_rules_need_no_spellings(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, tool: ToolName
) -> None:
    """Only the scratch root is write-allowed, so every spelling of a root is denied by the one rule."""
    repo = _repo(tmp_path)
    spec = _spec(repo, tool)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    monkeypatch.setattr(command_module, "_protected_path_denials", lambda *args: pytest.fail("expanded"))

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert settings["permissions"]["deny"] == [f"write_file({repo})", "mcp(*)"]
    assert [rule for rule in settings["permissions"]["allow"] if rule.startswith("write_file(")] == [
        f"write_file({runtime.scratch_root})"
    ]


def test_a_writable_root_nested_in_another_is_denied_in_every_spelling_between_them(
    tmp_path: Path, user_home: Path
) -> None:
    """Through the repository's grant, <repo>/A/.Git is the nested root's .git."""
    repo = _repo(tmp_path)
    (repo / "a").mkdir()
    spec = _spec(repo, ToolName.BUILD, extra_roots=["a"])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    deny = settings["permissions"]["deny"]
    for spelling in ("A/.Git", "a/.GIT", "A/.MCP.JSON", "A/.Claude", "a/.GEMINI", "a/.agentſ", "A/.dobby"):
        assert f"write_file({repo / spelling})" in deny, spelling
    below = _rules_below(deny, repo)
    for name, count in _PER_ROOT_SPELLINGS.items():
        assert below[name] == count
        assert below[f"a/{name}"] == 2 * count
    assert len(deny) == len(set(deny)) == 3 * sum(_PER_ROOT_SPELLINGS.values()) + 1


def test_a_nested_writable_root_with_too_many_spellings_is_refused(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "subdirectory").mkdir()
    spec = _spec(repo, ToolName.BUILD, extra_roots=["subdirectory"])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    with pytest.raises(RunnerError, match="more than 4096 agy permission rules.*nested"):
        build_gemini_settings(spec, runtime, ())


def test_the_protected_path_rule_limit_is_inclusive(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    monkeypatch.setattr(command_module, "MAX_PROTECTED_PATH_RULES", 488)

    settings, _env = build_gemini_settings(spec, runtime, ())
    assert len(settings["permissions"]["deny"]) == 489

    monkeypatch.setattr(command_module, "MAX_PROTECTED_PATH_RULES", 487)
    with pytest.raises(RunnerError, match="more than 487"):
        build_gemini_settings(spec, runtime, ())


def test_a_nested_writable_root_with_a_non_ascii_name_is_refused(tmp_path: Path, user_home: Path) -> None:
    """Unicode folding outside ASCII is not enumerated, so its spellings cannot all be denied."""
    repo = _repo(tmp_path)
    (repo / "café").mkdir()
    spec = _spec(repo, ToolName.BUILD, extra_roots=["café"])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    with pytest.raises(RunnerError, match="non-ASCII"):
        build_gemini_settings(spec, runtime, ())


def test_git_metadata_under_another_denied_path_needs_no_spellings_of_its_own(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every spelling of <main>/.git/worktrees/linked lies under a denied
    spelling of <main>/.git. Spelling it out too would take 8 * 1152 * 96 rules."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    main, linked = _linked_worktree(tmp_path)
    spec = _spec(linked, ToolName.BUILD, extra_roots=[str(main)])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    deny = settings["permissions"]["deny"]
    worktree_git_dir = main / ".git" / "worktrees" / "linked"
    assert f"write_file({worktree_git_dir})" in deny
    assert _rules_below(deny, main) == {**_PER_ROOT_SPELLINGS, ".git/worktrees/linked": 1}
    assert _rules_below(deny, linked) == _PER_ROOT_SPELLINGS
    assert len(deny) == len(set(deny)) == 2 * sum(_PER_ROOT_SPELLINGS.values()) + 2


def _git_config(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "config", *args], check=True)


def _build_deny(repo: Path, **extra) -> list[str]:
    spec = _spec(repo, ToolName.BUILD, **extra)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    settings, _env = build_gemini_settings(spec, runtime, ())
    return settings["permissions"]["deny"]


_BASE_RULES = sum(_PER_ROOT_SPELLINGS.values()) + 1


@pytest.mark.parametrize("value", [".husky/_", "{repo}/.husky/_"])
def test_a_hooks_directory_inside_the_repository_is_denied_in_every_spelling(
    tmp_path: Path, user_home: Path, value: str
) -> None:
    """husky v9 points core.hooksPath at .husky/_, which git ignores: a worker
    that wrote a hook there had it run by the next `git commit`, outside any
    sandbox, and detection saw nothing."""
    repo = _repo(tmp_path)
    _git_config(repo, "core.hooksPath", value.format(repo=repo))

    deny = _build_deny(repo)

    for spelling in (".husky/_", ".HUSKY/_", ".huſky/_", ".husKy/_"):
        assert f"write_file({repo / spelling})" in deny, spelling
    # .husky is five letters, s and k with three spellings each.
    assert _rules_below(deny, repo) == {**_PER_ROOT_SPELLINGS, ".husky/_": 72}
    assert len(deny) == len(set(deny)) == _BASE_RULES + 72


def test_a_hooks_directory_outside_every_writable_root_needs_no_rule(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    elsewhere = tmp_path / "elsewhere" / "hooks"
    _git_config(repo, "core.hooksPath", str(elsewhere))

    deny = _build_deny(repo)

    assert not any("elsewhere" in rule for rule in deny)
    assert len(deny) == _BASE_RULES


def test_the_default_hooks_directory_is_left_to_the_git_directory_rules(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    _git_config(repo, "core.hooksPath", ".git/hooks")

    assert len(_build_deny(repo)) == _BASE_RULES


def test_a_hooks_directory_that_is_the_whole_repository_refuses_the_run(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    _git_config(repo, "core.hooksPath", ".")

    with pytest.raises(RunnerError, match="holds the writable root"):
        _build_deny(repo)


def test_a_config_file_the_repository_includes_is_denied_in_every_spelling(tmp_path: Path, user_home: Path) -> None:
    """A worker that could edit it could set core.fsmonitor for the user's next git command."""
    repo = _repo(tmp_path)
    (repo / "team.inc").write_text("[core]\n\tautocrlf = false\n", encoding="utf-8")
    # Relative to the including file's directory, .git.
    _git_config(repo, "include.path", "../team.inc")
    _git_config(repo, "includeIf.onbranch:release/**.path", "../.gitconfig")

    deny = _build_deny(repo)

    assert f"write_file({repo / 'team.inc'})" in deny
    assert f"write_file({repo / 'TEAM.inc'})" in deny
    # Not read now and not there yet, but a condition can come true.
    assert f"write_file({repo / '.gitconﬁg'})" in deny
    assert _rules_below(deny, repo) == {**_PER_ROOT_SPELLINGS, "team.inc": 128, ".gitconfig": 640}


def test_another_worktree_its_hooks_and_any_include_s_hooks_or_template_are_denied(
    tmp_path: Path, user_home: Path
) -> None:
    """The review's repros: a relative core.hooksPath applies in a linked worktree
    nested in the repository, whose `.git` file names its git directory; an
    include for another branch sets a hooks path; a template's hooks run in a
    new clone. Short names, since every letter doubles the rules."""
    repo = _repo(tmp_path)
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", *identity, "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    _git_config(repo, "core.hooksPath", ".husky/_")
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "w"], check=True, capture_output=True)
    (repo / "r.cfg").write_text("[core]\n\thooksPath = rh\n[init]\n\ttemplateDir = tp\n", encoding="utf-8")
    _git_config(repo, "includeIf.onbranch:release.path", "../r.cfg")

    deny = _build_deny(repo)

    for spelling in ("w/.git", "W/.GIT", "w/.husky/_", "W/.HUſKY/_", "rh", "RH", "tp", "w/rh", "W/Tp"):
        assert f"write_file({repo / spelling})" in deny, spelling
    assert _rules_below(deny, repo) == {
        **_PER_ROOT_SPELLINGS,
        ".husky/_": 72,
        "rh": 4,
        "r.cfg": 16,
        "tp": 4,
        "w/.git": 2 * 8,
        "w/.husky/_": 2 * 72,
        "w/rh": 2 * 4,
        "w/tp": 2 * 4,
    }


def test_a_protected_path_too_deep_to_respell_refuses_the_run_and_names_it(tmp_path: Path, user_home: Path) -> None:
    """`.worktrees/feat/.git` has 147,456 spellings: no rule set can cover them, so the run does not start."""
    repo = _repo(tmp_path)
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", *identity, "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", ".worktrees/feat"], check=True, capture_output=True)

    with pytest.raises(RunnerError, match="more than 4096 agy permission rules") as raised:
        _build_deny(repo)

    assert "another worktree's .git" in str(raised.value)
    assert str(raised.value).endswith(f"The limit was reached at {repo / '.worktrees' / 'feat' / '.git'}.")


def test_a_path_of_any_length_is_spelled_without_recursing() -> None:
    """Recursing once per character, a 1000-character tail raised RecursionError instead of refusing the run."""
    with pytest.raises(RunnerError, match="more than 4096 agy permission rules"):
        command_module._protected_path_denials([Path("/r") / ("a/" * 500) / ".git"], [Path("/r")])

    tail = "1/" * 600 + "x"
    assert _spellings(tail) == [tail, tail[:-1] + "X"]
    assert command_module._protected_path_denials([Path("/r") / tail], [Path("/r")]) == [
        f"write_file(/r/{tail})",
        f"write_file(/r/{tail[:-1]}X)",
    ]


def test_where_a_protected_link_leads_inside_a_root_is_denied_too(tmp_path: Path, user_home: Path) -> None:
    """agy resolves links before matching rules: one for <repo>/.claude alone
    does not stop a write through it, or straight to cfg/claude."""
    repo = _repo(tmp_path)
    (repo / "cfg" / "claude").mkdir(parents=True)
    (repo / "cfg" / "mcp.json").write_text("{}", encoding="utf-8")
    (repo / ".claude").symlink_to("cfg/claude", target_is_directory=True)
    (repo / ".mcp.json").symlink_to(repo / "cfg" / "mcp.json")
    (repo / "cfg" / "husky" / "_").mkdir(parents=True)
    (repo / ".husky").symlink_to("cfg/husky", target_is_directory=True)
    _git_config(repo, "core.hooksPath", ".husky/_")

    deny = _build_deny(repo)

    for spelling in ("cfg/claude", "CFG/Claude", "cfg/mcp.json", "cfg/MCP.JSON", "cfg/husky/_", "Cfg/HUSKY/_"):
        assert f"write_file({repo / spelling})" in deny, spelling
    assert _rules_below(deny, repo) == {
        **_PER_ROOT_SPELLINGS,
        "cfg/claude": 8 * 64,
        "cfg/mcp.json": 8 * 192,
        ".husky/_": 72,
        "cfg/husky/_": 8 * 72,
    }


def test_a_link_leading_outside_every_root_adds_nothing(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    outside = tmp_path / "outside-claude"
    outside.mkdir()
    (repo / ".claude").symlink_to(outside, target_is_directory=True)

    deny = _build_deny(repo)

    assert not any("outside-claude" in rule for rule in deny)
    assert len(deny) == _BASE_RULES


@pytest.mark.asyncio
async def test_agy_reads_a_private_copy_of_the_output_schema(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run record's copy lies in the repository; agy's lies where no rule lets a worker write."""
    repo = _repo(tmp_path)
    seen: dict[str, object] = {}

    def capture() -> None:
        argv = launches[0]["argv"]
        path = Path(argv[argv.index("--json-schema") + 1])
        settings_path = Path(argv[argv.index("--settings") + 1])
        seen.update(
            path=path,
            schema=path.read_text(encoding="utf-8"),
            mode=stat.S_IMODE(path.stat().st_mode),
            allow=json.loads(settings_path.read_text(encoding="utf-8"))["permissions"]["allow"],
        )

    launches = _fake_agy(monkeypatch, _FakeAgy(_stream(_result(structured_output=_result_payload())), capture))
    runner = create_runner()

    response = await runner.run(ToolName.BUILD, _request(repo))

    assert response.status == RunStatus.SUCCESS, response.warnings
    private_root = paths_module.private_runtime_base(user_home) / response.task_id
    assert seen["path"] == private_root / "output-schema.json"
    record = repo / ".dobby" / "runs" / response.task_id / "output-schema.json"
    assert seen["schema"] == record.read_text(encoding="utf-8") == runner.worker_schema_path.read_text(encoding="utf-8")
    assert seen["mode"] == 0o600
    write_roots = [Path(rule[len("write_file("):-1]) for rule in seen["allow"] if rule.startswith("write_file(")]
    assert write_roots == [private_root / "scratch", repo]
    assert not any(root == seen["path"] or root in seen["path"].parents for root in write_roots)


def test_read_only_rules_never_query_git_metadata(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.RESEARCH)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    monkeypatch.setattr(command_module, "git_metadata_paths", lambda root: pytest.fail("queried git"))

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert f"write_file({repo})" in settings["permissions"]["deny"]


def test_a_mutating_repository_whose_git_metadata_cannot_be_found_fails_closed(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    monkeypatch.setattr(command_module, "git_metadata_paths", lambda root: None)

    with pytest.raises(RunnerError, match="git metadata"):
        build_gemini_settings(spec, runtime, ())


def test_system_temp_roots_are_denied_unless_they_hold_a_granted_root(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    unrelated = tmp_path / "system-temp"
    unrelated.mkdir()
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    # tmp_path holds the repository, as pytest's tmp_path does for a live run.
    monkeypatch.setattr(command_module, "system_temp_roots", lambda: (unrelated, tmp_path, repo / "nested"))

    settings, _env = build_gemini_settings(spec, runtime, ())

    deny = settings["permissions"]["deny"]
    assert f"read_file({unrelated})" in deny and f"write_file({unrelated})" in deny
    assert not any(rule.endswith(f"({tmp_path})") for rule in deny)
    # A temp root inside a granted root is still denied: it does not hold the root.
    assert f"read_file({repo / 'nested'})" in deny

    monkeypatch.setattr(command_module, "DENY_SYSTEM_TEMP_ROOTS", False)
    settings, _env = build_gemini_settings(spec, runtime, ())
    assert not any(str(unrelated) in rule for rule in settings["permissions"]["deny"])


def test_temp_root_denials_apply_to_read_only_runs_too(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    unrelated = tmp_path / "system-temp"
    unrelated.mkdir()
    spec = _spec(repo, ToolName.PLAN)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    monkeypatch.setattr(command_module, "system_temp_roots", lambda: (unrelated,))

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert settings["permissions"]["deny"][-3:] == [
        f"read_file({unrelated})", f"write_file({unrelated})", "mcp(*)",
    ]


def test_the_repository_is_never_the_workspace(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    command = build_gemini_command(spec, "agy", runtime, "{}", ())

    assert runtime.workspace != repo and repo not in runtime.workspace.parents
    assert list(runtime.workspace.iterdir()) == []
    assert "--add-dir" not in command.argv
    assert "--dangerously-skip-permissions" not in command.argv
    assert command.argv[command.argv.index("--model") + 1] == "gemini-test"
    assert command.argv[command.argv.index("--effort") + 1] == "medium"


@pytest.mark.parametrize("name", ["with(paren", "line\nbreak"])
def test_paths_that_cannot_be_written_as_rules_fail_closed(tmp_path: Path, user_home: Path, name: str) -> None:
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    spec = _spec(repo, ToolName.PLAN)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    with pytest.raises(RunnerError, match="cannot express this path"):
        build_gemini_settings(spec, runtime, ())


def _notes(tmp_path: Path) -> Path:
    notes = tmp_path / "notes"
    (notes / "plans").mkdir(parents=True)
    (notes / "plan.md").write_text("# Plan\n", encoding="utf-8")
    return notes.resolve()


def _no_repo_spec(tool: ToolName, **extra):
    return create_runner().prepare(
        tool,
        InvocationRequest(prompt="p", repo_root="no-repo", provider=Provider.GEMINI, model="gemini-test", **extra),
    )


def test_a_no_repo_run_may_read_only_what_it_names_and_write_none_of_it(tmp_path: Path, user_home: Path) -> None:
    notes = _notes(tmp_path)
    plan, folder = notes / "plan.md", notes / "plans"
    spec = _no_repo_spec(ToolName.PLAN, files=[str(plan)], extra_roots=[str(folder)])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert settings["permissions"] == {
        "allow": [
            f"write_file({runtime.scratch_root})",
            f"read_file({folder})",
            f"read_file({plan})",
            f"read_file({user_home / '.gitconfig'})",
        ],
        "deny": [f"write_file({folder})", f"write_file({plan})", "mcp(*)"],
    }
    # Neither the empty directory it works in nor any run's records are granted.
    assert not any(str(spec.repo_root) in rule for rule in settings["permissions"]["allow"])
    assert not any(".no-repo-runs" in rule for rule in settings["permissions"]["allow"])


def test_a_no_repo_run_that_names_nothing_reads_nothing_of_the_callers(tmp_path: Path, user_home: Path) -> None:
    spec = _no_repo_spec(ToolName.BRAINSTORM)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert settings["permissions"]["allow"] == [
        f"write_file({runtime.scratch_root})",
        f"read_file({user_home / '.gitconfig'})",
    ]


def test_a_repository_runs_files_add_no_rule(tmp_path: Path, user_home: Path) -> None:
    """A repository run's files are hints: its grants are its roots alone."""
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("x\n", encoding="utf-8")
    plain = _spec(repo, ToolName.PLAN)
    hinted = _spec(repo, ToolName.PLAN, files=[str(repo / "a.py"), "/etc/hosts"])
    runtime = runtime_module.prepare_gemini_runtime(plain.artifacts, {})

    settings, _env = build_gemini_settings(hinted, runtime, ())

    assert settings == build_gemini_settings(plain, runtime, ())[0]


def test_a_named_file_never_lifts_a_temp_denial(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named path in system temp is refused before the run; the rules would not open temp for one either."""
    notes = _notes(tmp_path)
    spec = _no_repo_spec(ToolName.PLAN, files=[str(notes / "plan.md")])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})
    # As if the folder holding the named file were a system temp directory.
    monkeypatch.setattr(command_module, "system_temp_roots", lambda: (notes,))

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert {f"read_file({notes})", f"write_file({notes})"} <= set(settings["permissions"]["deny"])
    assert f"read_file({notes / 'plan.md'})" in settings["permissions"]["allow"]


@pytest.mark.parametrize("no_repo", [True, False])
def test_the_worker_environment_names_a_repository_only_when_there_is_one(
    tmp_path: Path, user_home: Path, no_repo: bool
) -> None:
    repo = _repo(tmp_path)
    spec = _no_repo_spec(ToolName.PLAN) if no_repo else _spec(repo, ToolName.PLAN)

    text = command_module.gemini_prompt("rendered", spec, subagents=False)

    assert ("There is no repository." in text) is no_repo
    assert ("listing or searching the folder that holds a named file is denied" in text) is no_repo
    assert (f"The repository is at {spec.repo_root}. Use absolute paths" in text) is not no_repo
    assert ("Read AGENTS.md, CLAUDE.md or README.md at the repository root" in text) is not no_repo
    # Everything after that part is the same for both.
    assert text.endswith(
        "- Shell commands have no network access.\n"
        "- Put temporary files in $TMPDIR, your private scratch directory. The system temp directories are "
        "not accessible.\n"
        "- Do not use subagents.\n"
    )


def test_cleanup_removes_the_runtime_without_following_the_keychain_link(tmp_path: Path, user_home: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    runtime = runtime_module.prepare_gemini_runtime(artifacts, {"fetchaller": {"command": "x"}})
    link = runtime.home / "Library" / "Keychains"
    assert link.is_symlink()

    assert cleanup_private_runtime(runtime.private_root) is None

    assert not runtime.private_root.exists()
    assert (user_home / "Library" / "Keychains" / "login.keychain-db").read_text() == "secret"


def test_runtime_is_never_adopted_or_placed_in_temp(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    runtime_module.prepare_gemini_runtime(artifacts, {})
    with pytest.raises(RunnerError, match="already exists"):
        runtime_module.prepare_gemini_runtime(artifacts, {})

    monkeypatch.setattr(paths_module, "is_inside_temp", lambda path: True)
    (tmp_path / "second").mkdir()
    with pytest.raises(RunnerError, match="inside a system temp directory"):
        runtime_module.prepare_gemini_runtime(create_run_artifacts(_repo(tmp_path / "second")), {})


def test_danger_is_rejected_before_artifacts(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)

    with pytest.raises(InvocationValidationError, match="danger is not supported"):
        _spec(repo, ToolName.BUILD, danger=True)
    assert not (repo / ".dobby").exists()


def _result_payload(**structured) -> dict:
    body = {
        "summary": "done", "completeness": "full", "important_facts": ["f"], "next_steps": [],
        "files_changed": [], "warnings": [], "refused": False, "file_diffs": [],
    }
    body.update(structured)
    return body


def _stream(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def _result(status: str = "SUCCESS", **fields) -> dict:
    return {"event": "result", "result": {"status": status, **fields}}


def test_successful_result_is_accepted() -> None:
    outcome = read_outcome(_stream(_result(structured_output=_result_payload())), "", 0, interrupted=False)

    assert outcome.error is None
    assert outcome.worker_result.summary == "done"


def test_a_result_carrying_the_retired_review_manifest_does_not_match_the_schema() -> None:
    manifest = {"protocol": "multi_agent_v2", "agents": []}
    outcome = read_outcome(
        _stream(_result(structured_output=_result_payload(review_execution=manifest))), "", 0, interrupted=False
    )

    assert outcome.worker_result is None
    assert outcome.error == "agy returned no output matching the worker schema"


def test_denial_that_ends_a_turn_is_not_a_success() -> None:
    outcome = read_outcome(
        _stream(_result(response="", denied_actions=[{"action": "read_file"}])), "", 0, interrupted=False
    )

    assert outcome.worker_result is None
    assert outcome.stop_reason == StopReason.SANDBOX_VIOLATION
    assert "read_file" in outcome.error
    assert outcome.sandbox_violations == ("permission denied: read_file",)


@pytest.mark.parametrize(
    "status, stop, detail",
    [
        ("ERROR", StopReason.ERROR, "why"),
        ("CANCELED", StopReason.CANCELLED, "why"),
        ("INTERRUPTED", StopReason.CANCELLED, "why"),
        # Only a worker that stopped for input is told apart: it was not broken, it asked something.
        ("WAITING", StopReason.ERROR, "the worker stopped to wait for input (why)"),
    ],
)
def test_unsuccessful_statuses_are_errors(status: str, stop: StopReason, detail: str) -> None:
    outcome = read_outcome(_stream(_result(status, error="why")), "", 1, interrupted=False)

    assert outcome.worker_result is None
    assert outcome.stop_reason == stop
    assert outcome.error == f"agy ended with status {status}: {detail}"


@pytest.mark.parametrize(
    "events, delivered",
    [
        # A result event whose result is not an object is no result at all...
        ([{"event": "result", "result": "SUCCESS"}], False),
        # ...and never displaces a real one that came before it.
        ([_result(structured_output=_result_payload()), {"event": "result", "result": None}], True),
        # Another event carrying a result-shaped object is not the run's result.
        ([{"event": "step_update", "result": {"status": "SUCCESS", "structured_output": _result_payload()}}], False),
    ],
)
def test_only_result_events_with_an_object_count_as_the_result(events: list[dict], delivered: bool) -> None:
    outcome = read_outcome(_stream(*events), "", 0, interrupted=False)

    if delivered:
        assert outcome.error is None
        assert outcome.worker_result is not None and outcome.worker_result.summary == "done"
    else:
        assert outcome.worker_result is None
        assert outcome.error == "agy exited (0) without a result: no diagnostics"


def test_missing_result_reports_the_agy_error_line() -> None:
    outcome = read_outcome("", "noise\nAGY_ERROR: quota\nmore\n", 3, interrupted=False)

    assert outcome.error == "agy exited (3) without a result: AGY_ERROR: quota"


def test_an_interrupted_run_without_a_result_is_left_to_the_shared_salvage() -> None:
    stream = _stream(
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "looked at x"}},
    )

    outcome = read_outcome(stream, "", None, interrupted=True)

    assert outcome.error is None
    assert outcome.worker_result is None


@pytest.mark.asyncio
async def test_interrupted_run_salvages_partial_work_from_its_events(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))
    stream = _stream(
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "looked at x"}},
        {"event": "step_update", "step_update": {"step_type": "tool", "step_index": 1, "state": "DONE",
                                                 "tool_info": {"name": "view_file", "parameters": {"Path": "/x"}}}},
    )

    async def timed_out_exec(process, payload, stdout_log, stderr_log, *args, **kwargs):
        stdout_log.write_text(stream, encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return -15, True, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", timed_out_exec)

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.stop_reason == StopReason.TIMEOUT
    assert response.important_facts == [
        "Partial worker narration: looked at x",
        "Completed tool call: view_file: /x",
    ]
    assert "Result reconstructed from the stream; it was not delivered by the worker." in response.warnings


def test_tool_steps_map_to_progress_events() -> None:
    def step(state: str, **info) -> dict:
        return {"event": "step_update", "step_update": {
            "step_type": "tool", "step_index": 4, "state": state, "tool_info": {"name": "run_command", **info}}}

    started = map_gemini_event(step("ACTIVE", parameters={"CommandLine": "ls"}))
    failed = map_gemini_event(step("ERROR", error={"message": "denied"}))

    assert started == {"type": "tool_call", "toolCallId": "step-4", "title": "run_command: ls",
                       "kind": "execute", "status": "in_progress", "rawInput": {"command": "ls"}}
    assert failed["status"] == "failed"
    assert failed["content"][0]["content"]["text"] == "denied"
    assert map_gemini_event({"event": "init"}) is None


@pytest.mark.parametrize(
    "name, parameters, raw_input",
    [
        ("run_command", {"CommandLine": "ls -la", "Cwd": "/r"}, {"command": "ls -la"}),
        ("run_command", {"toolSummary": "no command"}, None),
        ("call_mcp_tool", {"ServerName": "ghidra", "ToolName": "t", "Arguments": {"a": 1}}, {"a": 1}),
        ("call_mcp_tool", {"ServerName": "ghidra", "ToolName": "t"}, None),
        ("view_file", {"Path": "/x"}, {"Path": "/x"}),
        ("view_file", None, None),
    ],
)
def test_tool_steps_carry_their_command_or_arguments_as_raw_input(name: str, parameters, raw_input) -> None:
    step = {"step_type": "tool", "step_index": 1, "state": "ACTIVE", "tool_info": {"name": name}}
    if parameters is not None:
        step["tool_info"]["parameters"] = parameters

    started = map_gemini_event({"event": "step_update", "step_update": step})

    assert started.get("rawInput") == raw_input
    assert ("rawInput" in started) is (raw_input is not None)


def test_a_finished_step_describes_its_call_in_full() -> None:
    """A step first seen finished is still identified by title, kind and input."""
    done = map_gemini_event({"event": "step_update", "step_update": {
        "step_type": "tool", "step_index": 9, "state": "DONE",
        "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ghidra", "ToolName": "list_functions",
                                                              "Arguments": {}}}}})

    assert done == {"type": "tool_call_update", "toolCallId": "step-9", "status": "completed",
                    "title": "ghidra.list_functions", "kind": "search", "rawInput": {}}


class _FakeAgy(StreamingFake):
    """Writes one canned stream, optionally editing the repo first."""

    pid = None

    def __init__(self, stdout: str, effect=None, *, stderr: str = "", returncode: int = 0) -> None:
        self.stdout_text = stdout
        self.stderr_text = stderr
        self.effect = effect
        self._final_returncode = returncode
        self.returncode = None

    async def communicate(self, payload: bytes):
        if self.effect:
            self.effect()
        self.returncode = self._final_returncode
        return self.stdout_text.encode(), self.stderr_text.encode()


def _fake_agy(monkeypatch: pytest.MonkeyPatch, run: _FakeAgy) -> list[dict]:
    launches: list[dict] = []

    async def ready(*args):
        return None

    monkeypatch.setattr(gemini_worker_module, "ensure_agy_ready", ready)

    async def create_process(argv, cwd, env, deadline, **kwargs):
        launches.append({"argv": argv, "cwd": cwd, "env": env, **kwargs})
        return run

    original = runner_module._create_process_with_deadline

    async def dispatch(argv, cwd, env, deadline, **kwargs):
        if "--input-format" in argv:
            return await create_process(argv, cwd, env, deadline, **kwargs)
        return await original(argv, cwd, env, deadline, **kwargs)

    monkeypatch.setattr(runner_module, "_create_process_with_deadline", dispatch)
    return launches


@pytest.mark.asyncio
async def test_runner_launches_agy_isolated_and_reports_the_change(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/venv")
    for name in ("DOBBY_PROBE_SECRET_TOKEN", "AWS_REGION", "SSH_AUTH_SOCK", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.setenv(name, "leak")
    monkeypatch.setenv("DOBBY_PROBE_PLAIN", "kept")
    run = _FakeAgy(
        _stream(_result(structured_output=_result_payload(files_changed=["new.txt"]))),
        effect=lambda: (repo / "new.txt").write_text("hi\n"),
    )
    launches = _fake_agy(monkeypatch, run)

    response = await create_runner().run(ToolName.BUILD, _request(repo))

    assert response.status == RunStatus.SUCCESS, response.warnings
    assert response.provider.value == "gemini"
    assert response.files_changed == ["new.txt"]
    launch = launches[0]
    assert launch["start_new_session"] is True
    assert launch["cwd"] != repo
    assert launch["env"]["HOME"] != str(user_home)
    assert launch["env"]["DOBBY_ACTIVE"] == "1"
    assert "VIRTUAL_ENV" not in launch["env"]
    assert "leak" not in launch["env"].values()
    assert launch["env"]["DOBBY_PROBE_PLAIN"] == "kept"
    private_root = paths_module.private_runtime_base(user_home) / response.task_id
    assert launch["env"]["TMPDIR"] == str(private_root / "scratch" / "tmp")
    assert not private_root.exists()
    assert "You are Gemini running" in (repo / ".dobby/runs" / response.task_id / "prompt.txt").read_text()
    assert not Path(launch["env"]["HOME"]).exists()


@pytest.mark.asyncio
async def test_read_only_run_that_claims_an_observed_write_is_an_error(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    run = _FakeAgy(
        _stream(_result(structured_output=_result_payload(files_changed=["sneaky.txt"]))),
        effect=lambda: (repo / "sneaky.txt").write_text("hi\n"),
    )
    _fake_agy(monkeypatch, run)

    response = await create_runner().run(ToolName.RESEARCH, _request(repo))

    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.SANDBOX_VIOLATION
    assert response.completeness == Completeness.BLOCKED
    assert response.sandbox_violations == [
        "Read-only tool reported worktree changes the wrapper also observed: sneaky.txt"
    ]


@pytest.mark.asyncio
async def test_mutating_run_that_changes_head_records_the_sandbox_violation(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)

    def commit() -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"],
            cwd=repo, check=True,
        )

    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(structured_output=_result_payload())), effect=commit))

    response = await create_runner().run(ToolName.BUILD, _request(repo))

    message = "Mutating tool changed git history or references, which Dobby does not allow"
    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.SANDBOX_VIOLATION
    assert response.sandbox_violations == [message]


@pytest.mark.asyncio
async def test_external_change_during_read_only_run_is_no_sandbox_violation(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    run = _FakeAgy(
        _stream(_result(structured_output=_result_payload())),
        effect=lambda: (repo / "user-edit.txt").write_text("hi\n"),
    )
    _fake_agy(monkeypatch, run)

    response = await create_runner().run(ToolName.RESEARCH, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert response.sandbox_violations == []


# ------------------------------------------------------------------ Item 1: process cleanup


async def _assert_gone(pid: int) -> None:
    """Wait, briefly, for a killed grandchild to be reaped.

    When its parent dies first the grandchild is reparented to launchd (or
    init), and ``kill(pid, 0)`` finds it until that reaps it. On macOS
    ``killpg(pgid, 0)`` already fails with EPERM for a group whose only member
    is exiting, which Dobby rightly takes as empty, so under load the
    grandchild can still be found for tens of milliseconds after a run
    returns. One that was never killed sleeps for 60 s and is still there.
    """
    for _ in range(1000):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"grandchild {pid} is still running")


@pytest.mark.asyncio
async def test_session_worker_exiting_with_grandchild_holding_stdout_reports_real_exit_code(
    tmp_path: Path,
) -> None:
    script = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(p.pid, flush=True); "
        "sys.exit(7)"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    started = time.monotonic()

    exit_code, timeout_hit, stall_hit = await runner_module._execute_process_with_streaming_logs(
        process,
        b"",
        stdout_log,
        stderr_log,
        timeout=10.0,
        kill_process_group=True,
    )
    elapsed = time.monotonic() - started
    grandchild_pid = int(stdout_log.read_text(encoding="utf-8").strip())

    assert exit_code == 7
    assert timeout_hit is False
    assert stall_hit is False
    assert elapsed < 4.0
    await _assert_gone(grandchild_pid)


@pytest.mark.asyncio
async def test_session_worker_timeout_kills_process_group_before_draining(tmp_path: Path) -> None:
    script = (
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(p.pid, flush=True); "
        "time.sleep(60)"
    )
    # A timeout that fires before the worker has started its grandchild proves
    # nothing (a loaded machine can take that long to start Python), so it is
    # retried with a longer one.
    for attempt, timeout in enumerate((0.3, 1.0, 3.0)):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout_log = tmp_path / f"stdout-{attempt}.log"
        stderr_log = tmp_path / f"stderr-{attempt}.log"
        started = time.monotonic()

        exit_code, timeout_hit, _stall_hit = await runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            stdout_log,
            stderr_log,
            timeout=timeout,
            kill_process_group=True,
        )
        elapsed = time.monotonic() - started
        printed = stdout_log.read_text(encoding="utf-8").strip()
        if printed:
            break
    else:
        pytest.fail("the worker never started its grandchild before the timeout")
    grandchild_pid = int(printed)

    assert timeout_hit is True
    assert exit_code is not None
    # Not the grandchild's 60 s: it holds the stdout pipe, so only killing the
    # whole group before draining ends the run this soon.
    assert elapsed < timeout + 3.0
    await _assert_gone(grandchild_pid)


@pytest.mark.asyncio
async def test_cancellation_after_direct_child_exit_kills_group_and_bounds_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "_ORPHANED_GROUP_GRACE_SECONDS", 5.0)
    script = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(p.pid, flush=True); "
        "sys.exit(0)"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    task = asyncio.create_task(
        runner_module._execute_process_with_streaming_logs(
            process, b"", stdout_log, stderr_log, timeout=10.0, kill_process_group=True
        )
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if process.returncode == 0 and stdout_log.exists() and stdout_log.read_text(encoding="utf-8").strip():
            break
        await asyncio.sleep(0.02)
    assert process.returncode == 0
    grandchild_pid = int(stdout_log.read_text(encoding="utf-8").strip())

    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    elapsed = time.monotonic() - started

    assert elapsed < 3.0
    await _assert_gone(grandchild_pid)


@pytest.mark.asyncio
async def test_cancellation_without_own_session_never_signals_group_and_bounds_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    killpg_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(process_module.os, "killpg", lambda pid, sig: killpg_calls.append((pid, sig)))
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)

    script = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        "print(p.pid, flush=True); "
        "sys.exit(0)"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    grandchild_pid: int | None = None
    try:
        task = asyncio.create_task(
            runner_module._execute_process_with_streaming_logs(
                process, b"", stdout_log, stderr_log, timeout=10.0, kill_process_group=False
            )
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if process.returncode == 0 and stdout_log.exists() and stdout_log.read_text(encoding="utf-8").strip():
                break
            await asyncio.sleep(0.02)
        assert process.returncode == 0
        grandchild_pid = int(stdout_log.read_text(encoding="utf-8").strip())

        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.monotonic() - started

        assert elapsed < 2.0
        assert killpg_calls == []
    finally:
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


_ESCAPING_WORKER = (
    "import os, sys, time\n"
    "pid = os.fork()\n"
    "if pid == 0:\n"
    "    os.setsid()\n"
    "    print(os.getpid(), flush=True)\n"
    "    time.sleep(60)\n"
    "    os._exit(0)\n"
    "time.sleep(0.3)\n"
    "sys.exit(5)\n"
)


async def _spawn_escaping_worker(script: str, *, start_new_session: bool):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=start_new_session,
    )


def _kill_pid_from_log(stdout_log: Path) -> None:
    text = stdout_log.read_text(encoding="utf-8").strip() if stdout_log.exists() else ""
    if text:
        try:
            os.kill(int(text.splitlines()[0]), signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.asyncio
async def test_descendant_that_escapes_the_group_cannot_hang_the_drain(tmp_path: Path) -> None:
    """A setsid() grandchild survives the group kill and keeps stdout open."""
    process = await _spawn_escaping_worker(_ESCAPING_WORKER, start_new_session=True)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    report = runner_module._ProcessIoReport()
    started = time.monotonic()
    try:
        exit_code, timeout_hit, stall_hit = await asyncio.wait_for(
            runner_module._execute_process_with_streaming_logs(
                process, b"", stdout_log, stderr_log, timeout=30.0, kill_process_group=True, io_report=report
            ),
            timeout=15.0,
        )
        elapsed = time.monotonic() - started
    finally:
        _kill_pid_from_log(stdout_log)

    assert exit_code == 5
    assert (timeout_hit, stall_hit) == (False, False)
    assert elapsed < 5.0
    assert report.pipes_held_after_group_kill is True
    assert stdout_log.read_text(encoding="utf-8").strip().isdigit()


@pytest.mark.asyncio
async def test_group_worker_whose_pipes_close_reports_no_escape(tmp_path: Path) -> None:
    process = await _spawn_escaping_worker("print('hi')", start_new_session=True)
    report = runner_module._ProcessIoReport()

    exit_code, _timeout_hit, _stall_hit = await runner_module._execute_process_with_streaming_logs(
        process, b"", tmp_path / "o.log", tmp_path / "e.log", timeout=10.0, kill_process_group=True, io_report=report
    )

    assert exit_code == 0
    assert report.pipes_held_after_group_kill is False
    assert (tmp_path / "o.log").read_text(encoding="utf-8") == "hi\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("level_triggered", [True, False])
async def test_level_triggered_cancel_closes_pipes_and_finishes_pumps_before_logs_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level_triggered: bool
) -> None:
    """anyio re-raises CancelledError at every await; the unwind must still be orderly."""
    closed: list[bool] = []
    original_close = runner_module._close_process_pipes
    monkeypatch.setattr(
        runner_module, "_close_process_pipes", lambda proc: (closed.append(True), original_close(proc))
    )
    handle_closed_when_pump_ended: list[bool] = []
    original_pump = runner_module._pump_process_stream

    async def recording_pump(stream, handle, *args, **kwargs):
        try:
            await original_pump(stream, handle, *args, **kwargs)
        finally:
            handle_closed_when_pump_ended.append(handle.closed)

    monkeypatch.setattr(runner_module, "_pump_process_stream", recording_pump)
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.3)
    # A setsid() grandchild keeps the pipes open, so the drain is still
    # running when the re-delivered cancels arrive.
    script = _ESCAPING_WORKER.replace("time.sleep(0.3)\nsys.exit(5)", "time.sleep(60)")
    process = await _spawn_escaping_worker(script, start_new_session=False)
    stdout_log = tmp_path / "o.log"
    task = asyncio.create_task(
        runner_module._execute_process_with_streaming_logs(
            process, b"", stdout_log, tmp_path / "e.log", timeout=30.0, kill_process_group=False
        )
    )
    try:
        deadline = time.monotonic() + 5.0
        while not (stdout_log.exists() and stdout_log.read_text(encoding="utf-8")) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        task.cancel()
        while level_triggered and not task.done():
            task.cancel()
            await asyncio.sleep(0.01)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
    finally:
        _kill_pid_from_log(stdout_log)

    assert process.returncode is not None
    # Either way the pipes are closed and both pumps finish while their log
    # files are still open.
    assert closed == [True]
    assert handle_closed_when_pump_ended == [False, False]


# Well over asyncio's 128 KiB StreamReader pause threshold: a pump that waited
# on the event sink before reading on would stop the pipe short of EOF.
_SLOW_LINE_COUNT = 1000
_SLOW_LINE_PAD = "x" * 400
_SLOW_LINES_WORKER = (
    "import json, sys\n"
    f"for index in range({_SLOW_LINE_COUNT}):\n"
    f"    sys.stdout.write(json.dumps({{'n': index, 'pad': {_SLOW_LINE_PAD!r}}}) + '\\n')\n"
    "sys.stdout.flush()\n"
)


def _slow_line(index: int) -> dict:
    return {"n": index, "pad": _SLOW_LINE_PAD}


@pytest.mark.asyncio
@pytest.mark.parametrize("kill_process_group", [True, False])
async def test_clean_exit_drains_fully_however_slow_the_event_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_process_group: bool
) -> None:
    """A completed wait saw the pipes reach EOF: its drain is never cut short."""
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.05)
    monkeypatch.setattr(runner_module, "_ORPHANED_GROUP_GRACE_SECONDS", 0.05)
    process = await _spawn_escaping_worker(_SLOW_LINES_WORKER, start_new_session=kill_process_group)
    report = runner_module._ProcessIoReport()
    delivered: list[dict] = []
    closed: list[bool] = []
    original_close = runner_module._close_process_pipes
    monkeypatch.setattr(
        runner_module, "_close_process_pipes", lambda proc: (closed.append(True), original_close(proc))
    )

    def per_line(chunk: bytes, carryover: bytes = b""):
        *lines, tail = (carryover + chunk).split(b"\n")
        return [json.loads(line) for line in lines if line.strip()], tail

    counts: list[int] = []

    async def slow_sink(event: dict, count: int) -> None:
        await asyncio.sleep(0.002)
        delivered.append(event)
        counts.append(count)

    exit_code, timeout_hit, stall_hit = await runner_module._execute_process_with_streaming_logs(
        process,
        b"",
        tmp_path / "o.log",
        tmp_path / "e.log",
        timeout=60.0,
        events_jsonl=tmp_path / "events.jsonl",
        event_sink=slow_sink,
        chunk_mapper=per_line,
        kill_process_group=kill_process_group,
        io_report=report,
    )

    expected = [_slow_line(index) for index in range(_SLOW_LINE_COUNT)]
    stdout_lines = (tmp_path / "o.log").read_text(encoding="utf-8").splitlines()
    assert sum(len(line) + 1 for line in stdout_lines) > 400 * 1024
    assert (exit_code, timeout_hit, stall_hit) == (0, False, False)
    assert [json.loads(line) for line in stdout_lines] == expected
    assert delivered == expected
    assert counts == list(range(1, _SLOW_LINE_COUNT + 1))
    assert [
        json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ] == expected
    assert closed == []
    assert report.pipes_held_after_group_kill is False


_LINES_THEN_HANG_WORKER = (
    "import json, sys, time\n"
    "for index in range(3):\n"
    "    sys.stdout.write(json.dumps({'n': index}) + '\\n')\n"
    "sys.stdout.flush()\n"
    "time.sleep(60)\n"
)


def _per_line_mapper(chunk: bytes, carryover: bytes = b""):
    *lines, tail = (carryover + chunk).split(b"\n")
    return [json.loads(line) for line in lines if line.strip()], tail


@pytest.mark.asyncio
@pytest.mark.parametrize("kill_process_group", [True, False])
async def test_timed_out_run_bounds_event_sink_delivery_but_keeps_full_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_process_group: bool
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", 0.2)
    process = await _spawn_escaping_worker(_LINES_THEN_HANG_WORKER, start_new_session=kill_process_group)
    report = runner_module._ProcessIoReport()
    delivered: list[dict] = []
    sink_cancelled: list[bool] = []

    async def stuck_sink(event: dict, _count: int) -> None:
        delivered.append(event)
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            sink_cancelled.append(True)
            raise

    started = time.monotonic()
    _exit_code, timeout_hit, stall_hit = await asyncio.wait_for(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=1.0,
            events_jsonl=tmp_path / "events.jsonl",
            event_sink=stuck_sink,
            chunk_mapper=_per_line_mapper,
            kill_process_group=kill_process_group,
            io_report=report,
        ),
        timeout=15.0,
    )

    assert (timeout_hit, stall_hit) == (True, False)
    assert time.monotonic() - started < 5.0
    # The stuck sink cannot hold back the log: every line reached stdout.log.
    assert (tmp_path / "o.log").read_text(encoding="utf-8").splitlines() == [
        json.dumps({"n": index}) for index in range(3)
    ]
    # events.jsonl is the durable history: complete although the sink only
    # ever saw the first event before it was cancelled.
    assert [
        json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ] == [{"n": index} for index in range(3)]
    assert delivered == [{"n": 0}]
    assert sink_cancelled == [True]
    # The pipes reached EOF once the worker died; only the sink was slow.
    assert report.pipes_held_after_group_kill is False


_LINES_THEN_EXIT_WORKER = (
    "import json, sys\n"
    "for index in range(3):\n"
    "    sys.stdout.write(json.dumps({'n': index}) + '\\n')\n"
    "sys.stdout.flush()\n"
)


@pytest.mark.asyncio
async def test_clean_exit_bounds_a_wedged_event_sink_by_the_run_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A progress client that never returns cannot hold a finished run past its timeout."""
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)
    process = await _spawn_escaping_worker(_LINES_THEN_EXIT_WORKER, start_new_session=False)
    sink_cancelled: list[bool] = []

    async def wedged_sink(_event: dict, _count: int) -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            sink_cancelled.append(True)
            raise

    started = time.monotonic()
    result = await asyncio.wait_for(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=2.0,
            events_jsonl=tmp_path / "events.jsonl",
            event_sink=wedged_sink,
            chunk_mapper=_per_line_mapper,
            kill_process_group=False,
        ),
        timeout=15.0,
    )
    elapsed = time.monotonic() - started

    assert result == (0, False, False)
    # Bounded by the remaining deadline, not by the short post-timeout drain.
    assert 1.0 < elapsed < 5.0
    assert sink_cancelled == [True]
    assert [
        json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ] == [{"n": index} for index in range(3)]


@pytest.mark.asyncio
async def test_clean_exit_past_its_deadline_still_gives_the_sink_the_post_timeout_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 3.0)
    process = await _spawn_escaping_worker(_LINES_THEN_EXIT_WORKER, start_new_session=False)
    delivered: list[int] = []

    async def slowish_sink(_event: dict, count: int) -> None:
        await asyncio.sleep(0.4)
        delivered.append(count)

    # The worker exits inside this timeout, but delivering its events takes
    # longer than what remains; the post-timeout drain is the floor.
    result = await runner_module._execute_process_with_streaming_logs(
        process,
        b"",
        tmp_path / "o.log",
        tmp_path / "e.log",
        timeout=0.6,
        events_jsonl=tmp_path / "events.jsonl",
        event_sink=slowish_sink,
        chunk_mapper=_per_line_mapper,
        kill_process_group=False,
    )

    assert result[1:] == (False, False)
    assert delivered == [1, 2, 3]


@pytest.mark.asyncio
async def test_mapper_failure_skips_its_chunk_but_never_stdout_logging(tmp_path: Path) -> None:
    script = (
        "import sys, time\n"
        "sys.stdout.write('one\\n'); sys.stdout.flush()\n"
        "time.sleep(0.3)\n"
        "sys.stdout.write('two\\n'); sys.stdout.flush()\n"
    )
    process = await _spawn_escaping_worker(script, start_new_session=False)
    mapper_calls: list[bytes] = []

    def broken_mapper(chunk: bytes, carryover: bytes = b""):
        mapper_calls.append(chunk)
        raise ValueError("mapper failed")

    async def sink(_event: dict, _count: int) -> None:
        raise AssertionError("no event can reach the sink")

    result = await asyncio.wait_for(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=10.0,
            events_jsonl=tmp_path / "events.jsonl",
            event_sink=sink,
            chunk_mapper=broken_mapper,
            kill_process_group=False,
        ),
        timeout=15.0,
    )

    assert result == (0, False, False)
    assert (tmp_path / "o.log").read_text(encoding="utf-8") == "one\ntwo\n"
    assert (tmp_path / "events.jsonl").read_bytes() == b""
    # A failure skips only its own chunk; later chunks are still mapped.
    assert mapper_calls == [b"one\n", b"two\n"]


_FLOOD_LINE_COUNT = 200
_FLOOD_WORKER = (
    "import json, sys\n"
    f"for index in range({_FLOOD_LINE_COUNT}):\n"
    "    sys.stdout.write(json.dumps({'n': index}) + '\\n')\n"
    "sys.stdout.flush()\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_maxsize", [5, 1024])
async def test_live_event_queue_is_bounded_and_drops_only_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queue_maxsize: int
) -> None:
    monkeypatch.setattr(runner_module, "_EVENT_SINK_QUEUE_MAXSIZE", queue_maxsize)
    process = await _spawn_escaping_worker(_FLOOD_WORKER, start_new_session=False)
    counts: list[int] = []

    async def slow_sink(_event: dict, count: int) -> None:
        await asyncio.sleep(0.001)
        counts.append(count)

    started = time.monotonic()
    result = await asyncio.wait_for(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=30.0,
            events_jsonl=tmp_path / "events.jsonl",
            event_sink=slow_sink,
            chunk_mapper=_per_line_mapper,
            kill_process_group=False,
        ),
        timeout=15.0,
    )

    expected = [{"n": index} for index in range(_FLOOD_LINE_COUNT)]
    assert result == (0, False, False)
    # A full queue at EOF still ends delivery promptly rather than waiting out
    # the 30 s deadline for a sentinel that never fit.
    assert time.monotonic() - started < 5.0
    assert [json.loads(line) for line in (tmp_path / "o.log").read_text(encoding="utf-8").splitlines()] == expected
    assert [
        json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ] == expected
    assert counts == sorted(set(counts))
    if queue_maxsize == 5:
        assert 0 < len(counts) < _FLOOD_LINE_COUNT
    else:
        assert counts == list(range(1, _FLOOD_LINE_COUNT + 1))


_LINES_THEN_ESCAPE_WORKER = (
    "import json, os, sys, time\n"
    "for index in range(3):\n"
    "    sys.stdout.write(json.dumps({'n': index}) + '\\n')\n"
    "sys.stdout.flush()\n"
    "if os.fork() == 0:\n"
    "    os.setsid()\n"
    "    sys.stderr.write(str(os.getpid()) + '\\n'); sys.stderr.flush()\n"
    "    time.sleep(60)\n"
    "    os._exit(0)\n"
    "time.sleep(60)\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("level_triggered", [True, False])
async def test_cancelled_run_cancels_the_pending_event_sink_before_closing_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level_triggered: bool
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", 0.2)
    events_closed: list[bool] = []
    original_exit = runner_module._EventEmitter.__exit__

    def recording_exit(self, *args):
        events_closed.append(True)
        return original_exit(self, *args)

    monkeypatch.setattr(runner_module._EventEmitter, "__exit__", recording_exit)
    # A setsid() grandchild keeps the pipes open after the kill, so the I/O
    # drain is still running when re-delivered cancels arrive and the outer
    # cleanup has to settle the sink itself.
    process = await _spawn_escaping_worker(_LINES_THEN_ESCAPE_WORKER, start_new_session=False)
    sink_cancelled: list[bool] = []
    events_open_when_sink_ended: list[bool] = []
    reached_sink = asyncio.Event()

    async def stuck_sink(event: dict, _count: int) -> None:
        reached_sink.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            sink_cancelled.append(True)
            # Slow to unwind: a caller that stops waiting early closes
            # events.jsonl under it.
            await asyncio.sleep(0.1)
            raise
        finally:
            events_open_when_sink_ended.append(not events_closed)

    task = asyncio.create_task(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=30.0,
            events_jsonl=tmp_path / "events.jsonl",
            event_sink=stuck_sink,
            chunk_mapper=_per_line_mapper,
            kill_process_group=False,
        )
    )
    await asyncio.wait_for(reached_sink.wait(), timeout=10.0)
    deadline = time.monotonic() + 10.0
    while not (tmp_path / "e.log").read_text(encoding="utf-8") and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    task.cancel()
    while level_triggered and not task.done():
        task.cancel()
        await asyncio.sleep(0.005)
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
    finally:
        _kill_pid_from_log(tmp_path / "e.log")

    assert process.returncode is not None
    assert sink_cancelled == [True]
    assert events_open_when_sink_ended == [True]
    assert events_closed == [True]


@pytest.mark.asyncio
async def test_timeout_during_termination_is_never_reported_as_a_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stall monitor must not fire while a timed-out worker is being killed."""
    monkeypatch.setattr(runner_module, "_STALL_CHECK_INTERVAL_SECONDS", 0.05)
    original_terminate = runner_module._terminate_process
    terminate_calls: list[bool] = []

    async def slow_terminate(process, *args, **kwargs):
        terminate_calls.append(True)
        # A worker that ignores SIGTERM keeps the kill escalation busy for a
        # while; the stall threshold elapses meanwhile.
        await asyncio.sleep(0.8)
        await original_terminate(process, *args, **kwargs)

    monkeypatch.setattr(runner_module, "_terminate_process", slow_terminate)
    process = await _spawn_escaping_worker("import time\ntime.sleep(60)\n", start_new_session=False)

    result = await asyncio.wait_for(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=0.2,
            stall_threshold_seconds=0.4,
            kill_process_group=False,
        ),
        timeout=15.0,
    )

    assert result[1:] == (True, False)
    assert terminate_calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("timed_out", [True, False])
async def test_stall_monitor_never_flags_a_stall_after_a_timeout(
    monkeypatch: pytest.MonkeyPatch, timed_out: bool
) -> None:
    monkeypatch.setattr(runner_module, "_STALL_CHECK_INTERVAL_SECONDS", 0.01)
    terminated: list[bool] = []

    async def fake_terminate(*_args, **_kwargs):
        terminated.append(True)

    monkeypatch.setattr(runner_module, "_terminate_process", fake_terminate)

    class _Live:
        returncode = None

    tracker = runner_module._StreamActivityTracker()
    tracker.last_activity -= 10.0
    stall_flag = [False]
    await asyncio.wait_for(
        runner_module._monitor_process_stall(_Live(), tracker, 1.0, stall_flag, timeout_flag=[timed_out], kill_process_group=False),
        timeout=5.0,
    )

    assert stall_flag == [not timed_out]
    assert terminated == ([] if timed_out else [True])


@pytest.mark.asyncio
async def test_without_a_threshold_silence_is_never_a_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    """agy is silent while its tools run, so its runs pass no stall threshold at all."""
    monkeypatch.setattr(runner_module, "_STALL_CHECK_INTERVAL_SECONDS", 0.01)
    terminated: list[bool] = []

    async def fake_terminate(*_args, **_kwargs):
        terminated.append(True)

    monkeypatch.setattr(runner_module, "_terminate_process", fake_terminate)

    class _Live:
        returncode = None

    tracker = runner_module._StreamActivityTracker()
    tracker.last_activity -= 10_000.0
    stall_flag = [False]
    await asyncio.wait_for(
        runner_module._monitor_process_stall(_Live(), tracker, None, stall_flag, timeout_flag=[False], kill_process_group=False),
        timeout=1.0,
    )

    assert stall_flag == [False]
    assert terminated == []


@pytest.mark.asyncio
async def test_gemini_runs_launch_without_a_stall_threshold(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))
    thresholds: list[object] = []

    async def recording_exec(process, payload, stdout_log, stderr_log, *args, **kwargs):
        thresholds.append(kwargs["stall_threshold_seconds"])
        stdout_log.write_text(_stream(_result(structured_output=_result_payload())), encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return 0, False, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", recording_exec)

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert thresholds == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize("stall_first", [True, False])
async def test_timeout_and_stall_are_exclusive_and_the_first_one_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stall_first: bool
) -> None:
    """Whichever ending fires first owns the run; the other never restarts the kill."""
    monkeypatch.setattr(runner_module, "_STALL_CHECK_INTERVAL_SECONDS", 0.05)
    original_terminate = runner_module._terminate_process
    terminate_calls: list[bool] = []
    finished_terminations: list[bool] = []

    async def slow_terminate(process, *args, **kwargs):
        terminate_calls.append(True)
        # A worker that ignores SIGTERM keeps the kill escalation busy while
        # the other deadline elapses.
        await asyncio.sleep(0.8)
        await original_terminate(process, *args, **kwargs)
        finished_terminations.append(True)

    monkeypatch.setattr(runner_module, "_terminate_process", slow_terminate)
    process = await _spawn_escaping_worker("import time\ntime.sleep(60)\n", start_new_session=False)

    result = await asyncio.wait_for(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "o.log",
            tmp_path / "e.log",
            timeout=0.4 if stall_first else 0.2,
            stall_threshold_seconds=0.2 if stall_first else 0.4,
            kill_process_group=False,
        ),
        timeout=15.0,
    )

    assert result[1:] == ((False, True) if stall_first else (True, False))
    # One escalation, never cancelled and restarted with a fresh grace.
    assert terminate_calls == [True]
    assert finished_terminations == [True]
    assert process.returncode is not None


_HANG_AFTER_ONE_LINE_WORKER = (
    "import json, sys, time\n"
    "sys.stdout.write(json.dumps({'n': 0}) + '\\n'); sys.stdout.flush()\n"
    "time.sleep(60)\n"
)


@pytest.mark.asyncio
async def test_a_sink_that_ignores_cancellation_costs_one_drain_period_not_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.3)
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", 0.2)
    process = await _spawn_escaping_worker(_HANG_AFTER_ONE_LINE_WORKER, start_new_session=False)
    release = asyncio.Event()
    cancels: list[bool] = []

    async def ignoring_sink(_event: dict, _count: int) -> None:
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancels.append(True)

    try:
        result = await asyncio.wait_for(
            runner_module._execute_process_with_streaming_logs(
                process,
                b"",
                tmp_path / "o.log",
                tmp_path / "e.log",
                timeout=0.3,
                events_jsonl=tmp_path / "events.jsonl",
                event_sink=ignoring_sink,
                chunk_mapper=_per_line_mapper,
                kill_process_group=False,
            ),
            timeout=15.0,
        )
    finally:
        release.set()
        await asyncio.sleep(0.05)

    assert result[1:] == (True, False)
    # The post-run drain cancelled the sink once and abandoned it; the final
    # cleanup did not cancel it again and wait out a second period.
    assert cancels == [True]


def _emitter_with_live_queue(tmp_path: Path, maxsize: int = 1024) -> runner_module._EventEmitter:
    # An emitter creates its log fresh, as each run does: the first is
    # events.jsonl, any later one in the same test gets its own file.
    path = tmp_path / "events.jsonl"
    while path.exists():
        path = tmp_path / f"events-{len(list(tmp_path.glob('events*.jsonl')))}.jsonl"
    return runner_module._EventEmitter(path, _per_line_mapper, live_queue_maxsize=maxsize)


@pytest.mark.asyncio
async def test_pump_maps_every_chunk_then_closes_live_delivery(tmp_path: Path) -> None:
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"n": 0}\n')
    reader.feed_data(b'{"n": 1}\n')
    reader.feed_eof()
    with _emitter_with_live_queue(tmp_path) as emitter, (tmp_path / "log").open("wb") as handle:
        await runner_module._pump_process_stream(reader, handle, None, emitter)
        assert emitter.live_closed is True
        items = []
        while not emitter.live_queue.empty():
            items.append(emitter.live_queue.get_nowait())
    assert items == [({"n": 0}, 1), ({"n": 1}, 2), None]
    assert (tmp_path / "log").read_bytes() == b'{"n": 0}\n{"n": 1}\n'
    assert (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines() == ['{"n": 0}', '{"n": 1}']

    # A missing stream still ends live delivery, and no emitter is fine too.
    with _emitter_with_live_queue(tmp_path) as empty, (tmp_path / "log2").open("wb") as handle:
        await runner_module._pump_process_stream(None, handle, None, empty)
        await runner_module._pump_process_stream(None, handle)
        assert empty.live_closed is True
        assert empty.live_queue.get_nowait() is None
        assert empty.live_queue.empty()


@pytest.mark.asyncio
async def test_cancelled_pump_still_closes_live_delivery(tmp_path: Path) -> None:
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"n": 0}\n')
    with _emitter_with_live_queue(tmp_path) as emitter, (tmp_path / "log").open("wb") as handle:
        pump = asyncio.create_task(runner_module._pump_process_stream(reader, handle, None, emitter))
        while emitter.live_queue.empty():
            await asyncio.sleep(0.01)
        pump.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pump
        assert [emitter.live_queue.get_nowait(), emitter.live_queue.get_nowait()] == [({"n": 0}, 1), None]


def test_emitter_drops_live_events_on_a_full_queue_but_records_every_one(tmp_path: Path) -> None:
    with _emitter_with_live_queue(tmp_path, maxsize=2) as emitter:
        events = emitter.feed_sync(b'{"n": 0}\n{"n": 1}\n{"n": 2}\n')
        # Closing a full queue cannot fit the sentinel; the closed flag ends
        # delivery instead.
        emitter.close_live()
        assert emitter.live_closed is True
        assert emitter.live_queue.get_nowait() == ({"n": 0}, 1)
        assert emitter.live_queue.get_nowait() == ({"n": 1}, 2)
        assert emitter.live_queue.empty()
        # Nothing is queued once live delivery closed.
        emitter.feed_sync(b'{"n": 3}\n')
        assert emitter.live_queue.empty()
    assert events == [{"n": 0}, {"n": 1}, {"n": 2}]
    assert [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()] == [
        {"n": index} for index in range(4)
    ]

    # Without live delivery nothing is queued at all.
    with runner_module._EventEmitter(tmp_path / "plain.jsonl", _per_line_mapper) as plain:
        assert plain.live_queue is None
        assert plain.feed_sync(b'{"n": 0}\n') == [{"n": 0}]
        plain.close_live()
    assert (tmp_path / "plain.jsonl").read_text(encoding="utf-8") == '{"n": 0}\n'


@pytest.mark.asyncio
async def test_live_delivery_ends_at_the_sentinel_or_once_closed_and_empty(tmp_path: Path) -> None:
    delivered: list[int] = []

    async def sink(_event: dict, count: int) -> None:
        delivered.append(count)
        if count == 1:
            raise RuntimeError("client went away")

    with _emitter_with_live_queue(tmp_path, maxsize=2) as full:
        full.feed_sync(b'{"n": 0}\n{"n": 1}\n')
        full.close_live()
        await asyncio.wait_for(runner_module._deliver_live_events(full, sink), timeout=5.0)
    # A failing sink call never stops delivery.
    assert delivered == [1, 2]

    delivered.clear()
    with _emitter_with_live_queue(tmp_path) as open_queue:
        consumer = asyncio.create_task(runner_module._deliver_live_events(open_queue, sink))
        open_queue.feed_sync(b'{"n": 0}\n')
        await asyncio.sleep(0.05)
        # Still open and empty: delivery waits for more.
        assert not consumer.done()
        open_queue.close_live()
        await asyncio.wait_for(consumer, timeout=5.0)
    assert delivered == [1]


@pytest.mark.asyncio
async def test_drain_event_sink_bounds_every_wait_and_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.1)

    async def slow() -> str:
        await asyncio.sleep(0.3)
        return "done"

    finishes_in_time = asyncio.create_task(slow())
    await runner_module._drain_event_sink(finishes_in_time, 5.0)
    assert finishes_in_time.result() == "done"

    bounded = asyncio.create_task(asyncio.sleep(60))
    started = time.monotonic()
    await runner_module._drain_event_sink(bounded, 0.05)
    assert bounded.cancelled()
    assert time.monotonic() - started < 2.0

    # A zero budget cancels straight away.
    immediate = asyncio.create_task(asyncio.sleep(60))
    await asyncio.sleep(0)
    await runner_module._drain_event_sink(immediate, 0.0)
    assert immediate.cancelled()

    # A sink that ignores its cancellation is abandoned after a bounded wait.
    release = asyncio.Event()

    async def stubborn() -> None:
        while not release.is_set():
            with suppress(asyncio.CancelledError):
                await asyncio.sleep(60)

    ignoring = asyncio.create_task(stubborn())
    await asyncio.sleep(0)
    started = time.monotonic()
    await runner_module._drain_event_sink(ignoring, 0.05)
    assert time.monotonic() - started < 2.0
    assert not ignoring.done()
    release.set()
    ignoring.cancel()
    await asyncio.wait({ignoring}, timeout=5.0)

    async def broken() -> None:
        raise ValueError("sink task failed")

    failing = asyncio.create_task(broken())
    await asyncio.sleep(0)
    await runner_module._drain_event_sink(failing, 0.0)
    # The failure was retrieved, so asyncio never logs it as unretrieved.
    assert failing._log_traceback is False
    assert isinstance(failing.exception(), ValueError)

    already_cancelled = asyncio.create_task(asyncio.sleep(60))
    already_cancelled.cancel()
    await runner_module._drain_event_sink(already_cancelled, 1.0)
    assert already_cancelled.cancelled()


@pytest.mark.asyncio
async def test_drain_event_sink_waits_through_redelivered_cancels_then_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 5.0)
    unwound: list[bool] = []

    async def slow_to_unwind() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)
            unwound.append(True)
            raise

    sink_task = asyncio.create_task(slow_to_unwind())
    await asyncio.sleep(0)
    drainer = asyncio.create_task(runner_module._drain_event_sink(sink_task, 30.0))
    await asyncio.sleep(0.02)
    while not drainer.done():
        drainer.cancel()
        await asyncio.sleep(0.005)

    assert drainer.cancelled()
    # Re-delivered cancels never cut the wait short of the sink task's end.
    assert sink_task.cancelled()
    assert unwound == [True]


@pytest.mark.asyncio
async def test_abandoned_drain_without_group_kill_closes_pipes_but_reports_no_group_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)
    script = _ESCAPING_WORKER.replace("time.sleep(0.3)\nsys.exit(5)", "time.sleep(60)")
    process = await _spawn_escaping_worker(script, start_new_session=False)
    stdout_log = tmp_path / "stdout.log"
    report = runner_module._ProcessIoReport()
    closed: list[bool] = []
    original_close = runner_module._close_process_pipes
    monkeypatch.setattr(
        runner_module, "_close_process_pipes", lambda proc: (closed.append(True), original_close(proc))
    )
    started = time.monotonic()
    try:
        _exit_code, timeout_hit, _stall_hit = await runner_module._execute_process_with_streaming_logs(
            process, b"", stdout_log, tmp_path / "e.log", timeout=0.6, kill_process_group=False, io_report=report
        )
    finally:
        _kill_pid_from_log(stdout_log)

    assert timeout_hit is True
    assert time.monotonic() - started < 5.0
    assert closed == [True]
    assert report.pipes_held_after_group_kill is False


def test_close_process_pipes_closes_the_transport_and_tolerates_its_absence() -> None:
    class _Transport:
        closed = False

        def close(self) -> None:
            self.closed = True

    class _Proc:
        _transport = _Transport()

    proc = _Proc()
    runner_module._close_process_pipes(proc)
    runner_module._close_process_pipes(object())

    assert proc._transport.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [True, False])
async def test_gemini_response_warns_when_a_descendant_held_the_pipes(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))

    async def exec_with_report(process, payload, stdout_log, stderr_log, *args, **kwargs):
        stdout_log.write_text(_stream(_result(structured_output=_result_payload())), encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        kwargs["io_report"].pipes_held_after_group_kill = held
        return 0, False, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", exec_with_report)

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert any("left the group" in warning for warning in response.warnings) is held


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome, interrupted",
    [((-15, True, False), True), ((-9, False, True), True), ((0, False, False), False)],
)
async def test_gemini_review_passes_run_model_and_interruption_to_evidence(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, outcome: tuple, interrupted: bool
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))
    seen: list[dict] = []
    original_collect = gemini_worker_module.collect_review_evidence

    def recording_collect(*args, **kwargs):
        seen.append(kwargs)
        return original_collect(*args, **kwargs)

    async def exec_with_outcome(process, payload, stdout_log, stderr_log, *args, **kwargs):
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return outcome

    original_read_outcome = gemini_worker_module.read_outcome
    outcome_interrupted: list[bool] = []

    def recording_read_outcome(*args, **kwargs):
        outcome_interrupted.append(kwargs["interrupted"])
        return original_read_outcome(*args, **kwargs)

    monkeypatch.setattr(gemini_worker_module, "collect_review_evidence", recording_collect)
    monkeypatch.setattr(gemini_worker_module, "read_outcome", recording_read_outcome)
    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", exec_with_outcome)

    await create_runner().run(
        ToolName.REVIEW,
        _request(repo, agents=[ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY], reasoning_effort="high"),
    )

    assert seen == [{"model": "gemini-test", "reasoning_effort": "high", "interrupted": interrupted}]
    # read_outcome is told about a stall as well as a timeout.
    assert outcome_interrupted == [interrupted]


@pytest.mark.asyncio
@pytest.mark.parametrize("start_new_session", [True, False])
async def test_timed_out_process_start_kills_group_only_for_own_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_new_session: bool
) -> None:
    killed_groups: list[tuple[int, int]] = []

    def record(proc, sig=signal.SIGKILL):  # type: ignore[no-untyped-def]
        killed_groups.append((proc.pid, sig))
        return False

    monkeypatch.setattr(process_module, "_kill_process_group", record)

    class _SlowStartProc:
        pid = 424242
        returncode = 0

    async def _fake_exec(*_args, **_kwargs):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            pass
        return _SlowStartProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    with pytest.raises(asyncio.TimeoutError):
        await process_module._create_process_with_deadline(
            ["true"], tmp_path, {}, deadline=time.monotonic() + 0.01, start_new_session=start_new_session
        )

    # The process already exited: whatever it left in its group is killed at once.
    assert killed_groups == ([(424242, signal.SIGKILL)] if start_new_session else [])


@pytest.mark.asyncio
async def test_a_start_cancelled_by_its_deadline_is_reported_as_the_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spawn its cleanup cancelled started nothing to stop, and its cancellation is not the caller's."""

    async def _fake_exec(*_args, **_kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(process_module, "_PROCESS_START_SETTLE_SECONDS", 0.05)

    with pytest.raises(asyncio.TimeoutError):
        await process_module._create_process_with_deadline(["codex"], tmp_path, {}, deadline=time.monotonic() + 0.01)


class _LateProc:
    pid = 434343

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    async def wait(self) -> int:
        return self.returncode or 0


@pytest.mark.asyncio
@pytest.mark.parametrize("start_new_session", [True, False])
@pytest.mark.parametrize("level_triggered", [True, False])
async def test_a_process_started_after_its_start_was_abandoned_is_terminated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_new_session: bool, level_triggered: bool
) -> None:
    killed_groups: list[tuple[int, int]] = []

    def record(proc, sig=signal.SIGKILL):  # type: ignore[no-untyped-def]
        # No such group (the fake pid leads none), so the leader itself is
        # terminated as a fallback.
        killed_groups.append((proc.pid, sig))
        return False

    monkeypatch.setattr(process_module, "_kill_process_group", record)
    late = _LateProc()
    spawned = asyncio.Event()

    async def _slow_exec(*_args, **_kwargs):
        # Ignores its cancellation and finishes spawning well after the
        # cleanup's own 0.1 s wait.
        loop = asyncio.get_running_loop()
        finish = loop.time() + 0.4
        while loop.time() < finish:
            with suppress(asyncio.CancelledError):
                await asyncio.sleep(finish - loop.time())
        spawned.set()
        return late

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _slow_exec)
    deadline = time.monotonic() + (30.0 if level_triggered else 0.01)
    start = asyncio.create_task(
        process_module._create_process_with_deadline(
            ["true"], tmp_path, {}, deadline=deadline, start_new_session=start_new_session
        )
    )
    await asyncio.sleep(0.02)
    if level_triggered:
        while not start.done():
            start.cancel()
            await asyncio.sleep(0.005)
        with pytest.raises(asyncio.CancelledError):
            await start
    else:
        with pytest.raises(asyncio.TimeoutError):
            await start

    # asyncio.wait_for waits for its cancelled inner task to finish, even
    # through re-delivered cancels, so the late process already exists and
    # was terminated before the start call returned.
    assert spawned.is_set()
    assert late.terminated is True
    # In its own session the whole group is asked to stop first; the group
    # is gone once the leader is, so it is never SIGKILLed.
    assert [entry for entry in killed_groups if entry[1] != 0] == (
        [(late.pid, signal.SIGTERM)] if start_new_session else []
    )


# ------------------------------------------------------------------ Item 4: private runtime


def test_runtime_failure_after_root_mkdir_removes_root_but_preserves_existing_root_and_keychain(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)

    # 1. An existing root is never adopted, and left alone.
    existing_artifacts = create_run_artifacts(repo)
    existing_root = paths_module.private_runtime_base(user_home) / existing_artifacts.run_dir.name
    existing_root.mkdir(parents=True, mode=0o700)
    sentinel = existing_root / "keep.txt"
    sentinel.write_text("do not delete", encoding="utf-8")

    with pytest.raises(RunnerError, match="already exists"):
        runtime_module.prepare_gemini_runtime(existing_artifacts, {})
    assert sentinel.read_text(encoding="utf-8") == "do not delete"

    # 2. A failure after the root exists removes it and never follows the
    #    keychain symlink.
    failing_artifacts = create_run_artifacts(repo)
    failing_root = paths_module.private_runtime_base(user_home) / failing_artifacts.run_dir.name

    def no_space(path, text):
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(runtime_module, "write_private_text", no_space)
    with pytest.raises(RunnerError, match="Could not prepare"):
        runtime_module.prepare_gemini_runtime(failing_artifacts, {})
    assert not failing_root.exists()
    assert (user_home / "Library" / "Keychains" / "login.keychain-db").read_text(encoding="utf-8") == "secret"


def test_runtime_base_refusals_reach_the_caller_and_create_nothing(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # user_home is passed explicitly throughout: nothing here may resolve the
    # real HOME, even if an environment patch were undone.
    repo = _repo(tmp_path)
    base = paths_module.private_runtime_base(user_home)
    base.parent.mkdir(parents=True, exist_ok=True)

    target = tmp_path / "elsewhere"
    target.mkdir()
    base.symlink_to(target, target_is_directory=True)
    with pytest.raises(RunnerError, match="must not be a symlink"):
        runtime_module.prepare_gemini_runtime(create_run_artifacts(repo), {}, user_home=user_home)
    assert list(target.iterdir()) == []
    base.unlink()

    base.mkdir(mode=0o700)
    real_uid = base.stat().st_uid
    with monkeypatch.context() as patch:
        patch.setattr(os, "geteuid", lambda: real_uid + 1)
        with pytest.raises(RunnerError, match="owned by uid"):
            runtime_module.prepare_gemini_runtime(create_run_artifacts(repo), {}, user_home=user_home)
    assert Path.home().resolve() == user_home
    assert list(base.iterdir()) == []


def test_runtime_base_open_errors_are_reported_as_runtime_failures(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))

    def denied(*args, **kwargs):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(paths_module, "_open_private_runtime_base", denied)

    with pytest.raises(RunnerError, match="Could not prepare the private Gemini runtime: .*denied"):
        runtime_module.prepare_gemini_runtime(artifacts, {}, user_home=user_home)


def test_runtime_lives_in_an_owner_only_base(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    base = paths_module.private_runtime_base(user_home)
    base.mkdir(parents=True)
    base.chmod(0o755)

    runtime = runtime_module.prepare_gemini_runtime(create_run_artifacts(repo), {}, user_home=user_home)

    assert stat.S_IMODE(base.stat().st_mode) == 0o700
    assert runtime.private_root.parent == base
    assert stat.S_IMODE(runtime.private_root.stat().st_mode) == 0o700


@pytest.mark.parametrize("failure", ["runner", "os"])
def test_runtime_setup_failure_reports_a_root_it_could_not_remove(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    repo = _repo(tmp_path)
    artifacts = create_run_artifacts(repo)

    def fail(path, text):
        if failure == "runner":
            raise RunnerError("refused")
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(runtime_module, "write_private_text", fail)
    monkeypatch.setattr(shutil, "rmtree", lambda *args, **kwargs: None)

    with pytest.raises(RunnerError, match="could not be fully removed"):
        runtime_module.prepare_gemini_runtime(artifacts, {}, user_home=user_home)

    root = paths_module.private_runtime_base(user_home) / artifacts.run_dir.name
    assert root.is_dir()
    assert not (root / "home" / "Library" / "Keychains").exists()
    assert (user_home / "Library" / "Keychains" / "login.keychain-db").read_text(encoding="utf-8") == "secret"


def test_runtime_setup_failure_that_cleans_up_reports_only_its_cause(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))

    def refuse(path, text):
        raise RunnerError("refused")

    monkeypatch.setattr(runtime_module, "write_private_text", refuse)

    with pytest.raises(RunnerError) as raised:
        runtime_module.prepare_gemini_runtime(artifacts, {}, user_home=user_home)
    assert str(raised.value) == "refused"
    assert not (paths_module.private_runtime_base(user_home) / artifacts.run_dir.name).exists()


def test_stdio_mcp_servers_keep_the_real_home_unless_they_set_their_own(tmp_path: Path, user_home: Path) -> None:
    """agy starts MCP servers with its private HOME, where their own config is absent."""
    artifacts = create_run_artifacts(_repo(tmp_path))
    servers = {
        "fetchaller": {"command": "fetchaller"},
        "ghidra": {"command": "ghidra-mcp", "env": {"GHIDRA": "1"}},
        "pinned": {"command": "pinned", "env": {"HOME": "/custom"}},
        "remote": {"serverUrl": "https://example.invalid/mcp"},
    }

    runtime = runtime_module.prepare_gemini_runtime(artifacts, servers, user_home=user_home)
    try:
        written = json.loads((runtime.home / ".gemini" / "config" / "mcp_config.json").read_text())["mcpServers"]
    finally:
        cleanup_private_runtime(runtime.private_root)

    assert written["fetchaller"] == {"command": "fetchaller", "env": {"HOME": str(user_home)}}
    assert written["ghidra"] == {"command": "ghidra-mcp", "env": {"GHIDRA": "1", "HOME": str(user_home)}}
    assert written["pinned"] == {"command": "pinned", "env": {"HOME": "/custom"}}
    # A remote server starts no process, so it gets no environment.
    assert written["remote"] == {"serverUrl": "https://example.invalid/mcp"}
    # The caller's mapping is not modified.
    assert servers["fetchaller"] == {"command": "fetchaller"}


def test_mcp_config_and_settings_are_created_with_mode_0600_from_start(
    tmp_path: Path, user_home: Path
) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.PLAN)
    old_umask = os.umask(0)
    try:
        runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {"fetchaller": {"command": "x"}})
        build_gemini_command(spec, "agy", runtime, "{}", ("fetchaller",))
    finally:
        os.umask(old_umask)

    mcp_config = runtime.home / ".gemini" / "config" / "mcp_config.json"
    assert stat.S_IMODE(mcp_config.stat().st_mode) == 0o600
    assert stat.S_IMODE(runtime.settings_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(runtime.output_schema_path.stat().st_mode) == 0o600


# ------------------------------------------------------------------ Item 5: Ghidra activity & MCP titles


def test_mcp_and_run_command_steps_get_sensible_progress_titles() -> None:
    mcp_step = {
        "event": "step_update",
        "step_update": {
            "step_index": 2,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_name": "call_mcp_tool",
            "tool_info": {
                "name": "call_mcp_tool",
                "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
            },
        },
    }
    mapped = map_gemini_event(mcp_step)
    assert mapped == {
        "type": "tool_call",
        "toolCallId": "step-2",
        "title": "ghidra.list_instances",
        "kind": "search",
        "status": "in_progress",
        "rawInput": {},
    }

    tool_only = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 3,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "call_mcp_tool", "parameters": {"ToolName": "decompile"}},
        },
    })
    assert tool_only["title"] == "decompile"

    server_only = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 5,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ghidra"}},
        },
    })
    assert server_only["title"] == "call_mcp_tool: ghidra"

    neither = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 6,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "call_mcp_tool", "parameters": {}},
        },
    })
    assert neither["title"] == "call_mcp_tool"

    summary_cmd = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 4,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "run_command", "parameters": {"toolSummary": "Check status"}},
        },
    })
    assert summary_cmd["title"] == "run_command: Check status"
    assert summary_cmd["kind"] == "execute"


def test_gemini_ghidra_activity_is_structural_only() -> None:
    stream = _stream(
        # Prose in model output must NOT count.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "agent_response",
                "text_delta": "mcp: ghidra/fake_tool started\ngh.dispatch_get('/fake_helper')",
            },
        },
        # Tool output text must NOT count.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 1,
                "state": "DONE",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "echo hi"},
                    "output": "gh.dispatch_post('/from_output')",
                },
            },
        },
        # Non-ghidra MCP call must NOT count.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 2,
                "state": "ACTIVE",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"ServerName": "fetchaller", "ToolName": "search"},
                },
            },
        },
        # Real Ghidra MCP call (ACTIVE + DONE -> counted once).
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 3,
                "state": "ACTIVE",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 3,
                "state": "DONE",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
                    "output": "ok",
                },
            },
        },
        # Real helper call in run_command CommandLine.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 4,
                "state": "ACTIVE",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "python3 -c \"gh.dispatch_get('/decompile_function')\""},
                },
            },
        },
    )

    mcp_calls, helper_calls = re_details_module.ghidra_activity(map_stream(map_gemini_chunk, stream))
    assert mcp_calls == ["list_instances"]
    assert helper_calls == ["decompile_function"]


def test_ghidra_mcp_call_counts_only_once_done_without_error() -> None:
    def ghidra_step(index: int, state: str, tool: str, **info: object) -> dict:
        return {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": index,
                "state": state,
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"ServerName": "ghidra", "ToolName": tool},
                    **info,
                },
            },
        }

    stream = _stream(
        ghidra_step(1, "ACTIVE", "never_finished"),
        ghidra_step(2, "ACTIVE", "failed_call"),
        ghidra_step(2, "DONE", "failed_call", error={"message": "no program"}),
        ghidra_step(3, "ERROR", "errored_call"),
        ghidra_step(4, "DONE", "worked", output="ok"),
        ghidra_step(5, "DONE", "empty_error_is_fine", error={}),
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 6,
                "state": "ACTIVE",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "gh.dispatch_get('/list_functions')"}},
            },
        },
    )

    mcp_calls, helper_calls = re_details_module.ghidra_activity(map_stream(map_gemini_chunk, stream))

    assert mcp_calls == ["worked", "empty_error_is_fine"]
    assert helper_calls == ["list_functions"]


@pytest.mark.asyncio
async def test_reverse_engineer_gemini_run_reports_ghidra_mcp_activity(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_mcp(user_home, {"ghidra": {"command": "ghidra-mcp"}})
    repo = _repo(tmp_path)
    stream = _stream(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
                    "output": "[]",
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "decompile_function"},
                    "output": "int main() {}",
                },
            },
        },
        _result(structured_output=_result_payload()),
    )
    _fake_agy(monkeypatch, _FakeAgy(stream))

    response = await create_runner().run(ToolName.REVERSE_ENGINEER, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert response.reverse_engineer_details is not None
    ghidra = response.reverse_engineer_details.ghidra
    assert ghidra is not None
    assert ghidra.configured is True
    assert ghidra.mode == GhidraUsageMode.DIRECT_MCP
    assert ghidra.mcp_calls == ["list_instances", "decompile_function"]
    assert ghidra.helper_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [True, False])
async def test_denied_actions_are_a_warning_only_beside_an_answer(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, answered: bool
) -> None:
    """A denial that ended the turn without an answer is the error itself, not an extra warning."""
    repo = _repo(tmp_path)
    fields = {"structured_output": _result_payload()} if answered else {"response": ""}
    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(denied_actions=[{"action": "read_file"}], **fields))))

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert ("agy denied permission for: read_file" in response.warnings) is answered
    assert response.status == (RunStatus.SUCCESS if answered else RunStatus.ERROR)


# ------------------------------------------------------------------ Item 6: exit status & violations


@pytest.mark.asyncio
async def test_nonzero_exit_after_success_result_is_an_error_for_normal_worker(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(structured_output=_result_payload())), stderr="boom\n", returncode=2))

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.ERROR
    assert response.completeness == Completeness.BLOCKED
    assert response.exit_code == 2
    assert "status 2" in response.summary


def _install_verified_lens_agy(monkeypatch: pytest.MonkeyPatch, *, returncode: int) -> None:
    """A fake agy whose two review lenses each deliver an attested result."""
    parent_id = "00000000-0000-0000-0000-000000000000"
    child_ids = ["11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"]
    names = ["dobby_review_correctness", "dobby_review_security"]

    async def ready(*_args):
        return None

    monkeypatch.setattr(gemini_worker_module, "ensure_agy_ready", ready)
    original_create = runner_module._create_process_with_deadline

    async def dispatch(argv, cwd, env, deadline, **kwargs):
        if "--input-format" not in argv:
            return await original_create(argv, cwd, env, deadline, **kwargs)
        home = Path(env["HOME"])
        # Read each lens's inlined assignment digest from the agent markdown.
        parent_calls = []
        for name, cid in zip(names, child_ids, strict=True):
            agent_text = (home / ".gemini/config/agents" / f"{name}.md").read_text(encoding="utf-8")
            digest_line = next(line for line in agent_text.splitlines() if "canonical assignment SHA-256:" in line)
            digest = digest_line.split(":")[-1].strip()
            msg = json.dumps(_result_payload(summary=f"Dobby assignment {digest}: ok", important_facts=[f"f-{name}"]))
            child_path = home / ".gemini/antigravity-cli/brain" / cid / ".system_generated/logs/transcript_full.jsonl"
            child_path.parent.mkdir(parents=True, exist_ok=True)
            child_path.write_text(
                json.dumps({
                    "source": "MODEL",
                    "tool_calls": [{"name": "send_message", "args": {"Recipient": json.dumps(parent_id), "Message": json.dumps(msg)}}],
                }) + "\n",
                encoding="utf-8",
            )
            parent_calls.append({
                "name": "invoke_subagent",
                "args": {"Prompt": '"Run your assignment."', "Role": '"Reviewer"', "TypeName": json.dumps(name)},
            })
        parent_path = home / ".gemini/antigravity-cli/brain" / parent_id / ".system_generated/logs/transcript_full.jsonl"
        parent_path.parent.mkdir(parents=True, exist_ok=True)
        parent_path.write_text(
            json.dumps({"source": "MODEL", "tool_calls": parent_calls}) + "\n",
            encoding="utf-8",
        )
        stream = _stream(
            {"event": "init", "conversation_id": parent_id},
            *(
                {"event": "step_update", "step_update": {"subagent_info": {"subagents": [{"type_name": n, "conversation_id": c}]}}}
                for n, c in zip(names, child_ids, strict=True)
            ),
            _result(structured_output=_result_payload()),
        )
        return _FakeAgy(stream, returncode=returncode)

    monkeypatch.setattr(runner_module, "_create_process_with_deadline", dispatch)


@pytest.mark.asyncio
async def test_nonzero_exit_after_success_result_with_verified_review_lenses_is_partial_success(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _install_verified_lens_agy(monkeypatch, returncode=1)

    response = await create_runner().run(
        ToolName.REVIEW,
        _request(repo, agents=[ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY]),
    )

    assert response.status == RunStatus.SUCCESS
    assert response.completeness == Completeness.PARTIAL
    assert response.stop_reason == StopReason.ERROR
    assert any("status 1" in warning for warning in response.warnings)


def test_read_outcome_preserves_step_violations_and_ignores_nonzero_exit_when_interrupted() -> None:
    stream = _stream(
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "tool_info": {"error": {"message": "permission check failed: /etc/passwd\nextra"}},
            },
        },
        _result(response="", denied_actions=[{"action": "read_file"}]),
    )
    denied_outcome = read_outcome(stream, "", 0, interrupted=False)
    assert denied_outcome.stop_reason == StopReason.SANDBOX_VIOLATION
    assert denied_outcome.sandbox_violations == ("permission check failed: /etc/passwd",)

    interrupted_outcome = read_outcome(
        _stream(_result(structured_output=_result_payload())), "", -15, interrupted=True
    )
    assert interrupted_outcome.error is None
    assert interrupted_outcome.stop_reason is None


# ------------------------------------------------------------------ Item 7: provider-aware messages


def test_review_details_and_timeout_warning_are_provider_aware(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    runner = create_runner()
    gemini_spec = runner.prepare(
        ToolName.REVIEW,
        _request(repo, agents=[ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY]),
    )
    codex_spec = runner.prepare(
        ToolName.REVIEW,
        InvocationRequest(
            prompt="p",
            repo_root=str(repo),
            provider="codex",
            model="test-model",
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY],
        ),
    )

    fake_worker = WorkerResult(
        summary="x",
        completeness=Completeness.FULL,
        important_facts=[],
        next_steps=[],
        files_changed=[],
        warnings=[],
    )
    gemini_details = review_details_for_spec(gemini_spec, worker_result=fake_worker)
    codex_details = review_details_for_spec(codex_spec, worker_result=fake_worker)
    bg_gemini = background_runs_module.BackgroundRunManager._background_failure_response(gemini_spec, "x")
    bg_codex = background_runs_module.BackgroundRunManager._background_failure_response(codex_spec, "x")

    assert gemini_details.orchestration_protocol == ReviewOrchestrationProtocol.AGY_SUBAGENTS
    assert gemini_details.execution_evidence is None
    assert codex_details.orchestration_protocol == ReviewOrchestrationProtocol.MULTI_AGENT_V2
    # A parent's answer is never evidence: only verified rollouts or transcripts are.
    assert codex_details.execution_evidence is None
    assert codex_details.execution_manifest is None
    # Without evidence nothing is vouched for, and no lens counts as complete.
    for details in (gemini_details, codex_details):
        assert (details.manifest_validated, details.coverage_complete) == (False, False)
    assert bg_gemini.review_details.orchestration_protocol == ReviewOrchestrationProtocol.AGY_SUBAGENTS
    assert bg_codex.review_details.orchestration_protocol == ReviewOrchestrationProtocol.MULTI_AGENT_V2

    assert finalize_module.timeout_warning(gemini_spec).startswith("Gemini run timed out")
    assert "Codex" not in finalize_module.timeout_warning(gemini_spec)
    assert finalize_module.timeout_warning(codex_spec).startswith("Codex run timed out")

    # Gemini orchestrated review keeps the review effort (here the default,
    # `high`); Codex's coordinator uses low.
    assert gemini_spec.reasoning_effort == "high"
    assert codex_spec.reasoning_effort == "low"


# ------------------------------------------------------------------ Item 8: ensure_agy_ready


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "returncode, stdout, stderr, expected_fragment",
    [
        (2, b"", b"auth failed\n", "(exit 2): auth failed"),
        (0, b"not a semver\n", b"", "(exit 0): not a semver"),
        (1, b"", b"", "(exit 1): no output"),
        (1, b"", b"x" * 250 + b"\n", "(exit 1): " + "x" * 200 + "…"),
    ],
)
async def test_ensure_agy_ready_reports_exit_status_and_output_excerpt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: bytes,
    stderr: bytes,
    expected_fragment: str,
) -> None:
    class _Proc:
        def __init__(self) -> None:
            self.returncode = returncode

        async def communicate(self, _payload: bytes):
            return stdout, stderr

    monkeypatch.setattr(runtime_module.sys, "platform", "darwin")
    monkeypatch.setattr(binaries_module, "_create_process_with_deadline", lambda *a, **k: asyncio.sleep(0, result=_Proc()))

    with pytest.raises(RunnerError) as caught:
        await runtime_module.ensure_agy_ready("agy", tmp_path, {}, time.monotonic() + 5.0)
    assert expected_fragment in str(caught.value)


# Cancellation and timeout reaping of the real `agy --version` child is
# covered in tests/test_subprocess_cancellation.py.


@pytest.mark.parametrize("platform, supported", [("darwin", True), ("linux", False)])
def test_gemini_platform_check(monkeypatch: pytest.MonkeyPatch, platform: str, supported: bool) -> None:
    monkeypatch.setattr(runtime_module.sys, "platform", platform)

    if supported:
        runtime_module.ensure_gemini_platform()
    else:
        with pytest.raises(RunnerError, match="only supported on macOS"):
            runtime_module.ensure_gemini_platform()


@pytest.mark.asyncio
async def test_gemini_off_macos_fails_before_the_private_runtime_is_prepared(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)

    def refuse() -> None:
        raise RunnerError("The gemini provider is only supported on macOS")

    monkeypatch.setattr(gemini_worker_module, "ensure_gemini_platform", refuse)
    monkeypatch.setattr(
        gemini_worker_module, "prepare_gemini_runtime", lambda *args, **kwargs: pytest.fail("runtime prepared")
    )

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.ERROR
    assert response.summary == "The gemini provider is only supported on macOS"
    assert response.sandbox_violations == []
    assert not paths_module.private_runtime_base(user_home).exists()


@pytest.mark.asyncio
async def test_agy_version_check_gets_the_same_filtered_environment(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    monkeypatch.setenv("DOBBY_PROBE_SECRET_TOKEN", "leak")
    seen: list[dict[str, str]] = []

    async def ready(binary, cwd, env, deadline):
        seen.append(env)
        raise RunnerError("stop here")

    monkeypatch.setattr(gemini_worker_module, "ensure_agy_ready", ready)

    await create_runner().run(ToolName.PLAN, _request(repo))

    assert "DOBBY_PROBE_SECRET_TOKEN" not in seen[0]
    assert seen[0]["DOBBY_ACTIVE"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_message",
    [
        "The gemini provider is only supported on macOS",
        "Antigravity CLI not found: agy. Set AGY_BINARY or install `agy`.",
        "agy 1.5.23 is too old; Dobby needs 1.5.24 or newer",
    ],
)
async def test_ensure_agy_ready_failures_are_not_sandbox_violations(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, error_message: str
) -> None:
    repo = _repo(tmp_path)

    async def fail_ready(*_args):
        raise RunnerError(error_message)

    monkeypatch.setattr(gemini_worker_module, "ensure_agy_ready", fail_ready)

    response = await create_runner().run(
        ToolName.REVIEW,
        _request(repo, agents=[ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY]),
    )

    assert response.status == RunStatus.ERROR
    assert response.sandbox_violations == []
    assert response.review_details is not None
    assert response.review_details.orchestration_protocol == ReviewOrchestrationProtocol.AGY_SUBAGENTS
    assert "Codex" not in response.summary


# ------------------------------------------------------------------ Item 9: post-run parity


@pytest.mark.asyncio
async def test_read_only_gemini_worker_warns_on_unobserved_reported_files(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(structured_output=_result_payload(files_changed=["ghost.py"])))))

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert response.files_changed == []
    assert any("Worker reported file changes that wrapper did not observe: ghost.py" in w for w in response.warnings)


@pytest.mark.asyncio
async def test_gemini_timed_out_post_run_snapshot_downgrades_full_to_partial(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(structured_output=_result_payload()))))

    original_snapshot = runner_module._capture_repo_snapshot_with_deadline
    calls = [0]

    async def flaky_snapshot(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise asyncio.TimeoutError
        return await original_snapshot(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", flaky_snapshot)

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert response.completeness == Completeness.PARTIAL
    assert any("Post-run repo snapshot timed out" in w for w in response.warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, agents, stream_events, expected_status, expected_completeness",
    [
        # Direct single-lens review with salvaged partial output -> partial success.
        (
            ToolName.REVIEW,
            [ReviewAgent.CORRECTNESS],
            [{"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "found bug"}}],
            RunStatus.SUCCESS,
            Completeness.PARTIAL,
        ),
        # Direct single-lens review with nothing salvaged -> error / blocked.
        (
            ToolName.REVIEW,
            [ReviewAgent.CORRECTNESS],
            [],
            RunStatus.ERROR,
            Completeness.BLOCKED,
        ),
        # Direct single-lens review with a blocked result on timeout -> error / blocked.
        (
            ToolName.REVIEW,
            [ReviewAgent.CORRECTNESS],
            [_result(structured_output=_result_payload(completeness="blocked"))],
            RunStatus.ERROR,
            Completeness.BLOCKED,
        ),
        # Non-review tool with salvaged partial output -> still error / blocked.
        (
            ToolName.PLAN,
            [],
            [{"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "half plan"}}],
            RunStatus.ERROR,
            Completeness.BLOCKED,
        ),
    ],
)
async def test_direct_single_lens_review_timeout_salvage_matches_codex(
    tmp_path: Path,
    user_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool: ToolName,
    agents: list[ReviewAgent],
    stream_events: list[dict],
    expected_status: RunStatus,
    expected_completeness: Completeness,
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))

    async def timed_out_exec(process, payload, stdout_log, stderr_log, *args, **kwargs):
        stdout_log.write_text(_stream(*stream_events), encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return -15, True, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", timed_out_exec)

    response = await create_runner().run(tool, _request(repo, agents=agents))

    assert response.status == expected_status
    assert response.completeness == expected_completeness
    assert response.stop_reason == StopReason.TIMEOUT
    assert any("Gemini run timed out" in w for w in response.warnings)


# ------------------------------------------------------------------ stalls


@pytest.mark.asyncio
async def test_gemini_timeout_without_stall_reports_a_timeout_not_a_stall(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))

    async def timed_out_exec(process, payload, stdout_log, stderr_log, *args, **kwargs):
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return -15, True, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", timed_out_exec)

    response = await create_runner().run(ToolName.PLAN, _request(repo, timeout_seconds=600))

    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.TIMEOUT
    assert response.summary == "Gemini run timed out after 600 seconds"
    assert not any("stalled" in warning for warning in response.warnings)


@pytest.mark.parametrize("tool, warned", [(ToolName.BUILD, True), (ToolName.VALIDATE, True), (ToolName.PLAN, False)])
def test_worker_prompt_says_where_temp_files_go_and_that_git_metadata_is_read_only(
    tmp_path: Path, user_home: Path, tool: ToolName, warned: bool
) -> None:
    spec = _spec(_repo(tmp_path), tool)

    prompt = command_module.gemini_prompt("Do it.", spec, subagents=False)

    assert "Put temporary files in $TMPDIR" in prompt
    assert ("git metadata is read-only" in prompt) is warned
    assert (".dobby/ holds Dobby's run records and is read-only" in prompt) is warned
    assert (
        "- .codex/, .agents/, .claude/, .gemini/ and .mcp.json hold agent configuration and are read-only." in prompt
    ) is warned


@pytest.mark.parametrize("subagents", [False, True])
def test_only_an_orchestrating_parent_may_use_subagents(tmp_path: Path, user_home: Path, subagents: bool) -> None:
    spec = _spec(_repo(tmp_path), ToolName.REVIEW)

    prompt = command_module.gemini_prompt("Do it.", spec, subagents=subagents)

    assert ("- Do not use subagents." in prompt) is not subagents


@pytest.mark.asyncio
async def test_gemini_reverse_engineer_prompt_uses_call_mcp_tool_and_offers_no_helper(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """agy calls MCP tools through call_mcp_tool, and its sandboxed shell
    cannot reach a Ghidra bridge socket, so no helper fallback is offered."""
    _write_mcp(user_home, {"ghidra": {"command": "ghidra-mcp"}})
    repo = _repo(tmp_path)
    # Even a granted root holding the bridge helper is not offered to agy.
    helper = tmp_path / "ghidra-mcp"
    helper.mkdir()
    (helper / "bridge_mcp_ghidra.py").write_text("", encoding="utf-8")
    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(structured_output=_result_payload()))))

    response = await create_runner().run(ToolName.REVERSE_ENGINEER, _request(repo, extra_roots=[str(helper)]))

    prompt = (repo / ".dobby/runs" / response.task_id / "prompt.txt").read_text()
    assert 'call_mcp_tool(ServerName="ghidra", ToolName="list_instances")' in prompt
    assert "mcp__" not in prompt
    assert "No Ghidra helper is mounted for this run" in prompt
    assert "bridge_mcp_ghidra.py" not in prompt


@pytest.mark.asyncio
async def test_a_run_that_ended_on_its_own_without_a_result_is_not_salvaged(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Salvage is for runs Dobby stopped; one that ended badly by itself is an error."""
    repo = _repo(tmp_path)
    _fake_agy(monkeypatch, _FakeAgy(""))
    stream = _stream({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "half"}})

    async def failed_exec(process, payload, stdout_log, stderr_log, *args, **kwargs):
        stdout_log.write_text(stream, encoding="utf-8")
        stderr_log.write_text("AGY_ERROR: quota\n", encoding="utf-8")
        return 1, False, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", failed_exec)

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.ERROR
    assert response.important_facts == []
    assert response.summary == "agy exited (1) without a result: AGY_ERROR: quota"


def _tokens(input_tokens: int, cached: int = 0, output: int = 1, reasoning: int | None = None) -> TokenUsage:
    return TokenUsage(
        input_tokens=input_tokens, cached_input_tokens=cached, output_tokens=output, reasoning_tokens=reasoning
    )


def _evidence(*lenses: tuple[bool, TokenUsage | None]) -> ReviewEvidence:
    """One lens per (started, tokens), in the order the definitions come."""
    definitions = selected_review_agent_definitions(
        [ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY, ReviewAgent.REGRESSION][: len(lenses)]
    )
    return ReviewEvidence(
        lenses=[
            LensEvidence(definition, [f"{index}" * 8] if started else [], tokens=tokens)
            for index, (definition, (started, tokens)) in enumerate(zip(definitions, lenses, strict=True))
        ],
        global_issues=[],
    )


def test_a_reviews_tokens_add_each_started_reviewer_to_the_parent() -> None:
    evidence = _evidence((True, _tokens(10, 1, 2)), (True, _tokens(20, 2, 3)))

    assert gemini_worker_module.review_tokens(_tokens(5, 0, 1, 4), evidence) == (_tokens(35, 3, 6), True)


@pytest.mark.parametrize(
    ("parent", "lenses", "complete"),
    [
        (None, ((True, _tokens(10)), (True, _tokens(20))), False),
        (_tokens(5), ((True, _tokens(10)), (True, None)), False),
        # A lens that never started used nothing, so it never leaves the count short.
        (_tokens(5), ((True, _tokens(10)), (False, None)), True),
    ],
)
def test_a_reviews_tokens_are_complete_only_with_the_parent_and_every_started_reviewer(
    parent: TokenUsage | None, lenses: tuple, complete: bool
) -> None:
    tokens, counted_all = gemini_worker_module.review_tokens(parent, _evidence(*lenses))

    assert counted_all is complete
    expected = sum(part.input_tokens for part in (parent, *(t for _s, t in lenses)) if part is not None)
    assert tokens is not None and tokens.input_tokens == expected


def test_a_review_with_nothing_counted_has_no_tokens() -> None:
    assert gemini_worker_module.review_tokens(None, _evidence((True, None), (False, None))) == (None, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "tokens", "complete"),
    [
        ({"input_tokens": 10, "output_tokens": 2, "cache_read_tokens": 5, "thinking_tokens": 1}, _tokens(15, 5, 2, 1), True),
        (None, None, False),
    ],
)
async def test_a_direct_gemini_run_counts_the_results_usage(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch, usage: dict | None, tokens, complete: bool
) -> None:
    repo = _repo(tmp_path)
    fields = {"structured_output": _result_payload()}
    if usage is not None:
        fields["usage"] = usage
    _fake_agy(monkeypatch, _FakeAgy(_stream(_result(**fields))))

    response = await create_runner().run(ToolName.PLAN, _request(repo))

    assert response.status == RunStatus.SUCCESS
    assert (response.run_usage.tokens, response.run_usage.tokens_complete) == (tokens, complete)
    # This runner has no usage service, so the run's share of the limits is not measured.
    assert response.run_usage.note == "Dobby had no reading of Gemini's usage from just before the run."
