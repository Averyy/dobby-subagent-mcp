"""Invariants that mutation testing proved no other test was pinning.

Every test here was written against a specific surviving mutant: a one-token
change to the source that the rest of the suite accepted silently. They are
grouped by the guarantee they protect, and each docstring names the mutation it
kills so the intent survives future refactoring.
"""

import json
from pathlib import Path
import subprocess

import pytest

from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.backends.codex.command import build_codex_command
from dobby_subagent_mcp.models import (
    Completeness,
    InvocationRequest,
    ReviewAgent,
    ToolName,
    WorkerResult,
)
from dobby_subagent_mcp.paths import (
    git_worktree_top_level,
)
from dobby_subagent_mcp.prompts import PromptLoader
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.backends.codex.rollouts import (
    _assignment_digest_from_message,
    _canonical_spawn_contract,
    _looks_like_opaque_encrypted_message,
)
from dobby_subagent_mcp.result_contract import _strict_worker_result
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from test_runner_schema import _fernet_shaped_token

ASSETS = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"


def _runner(spawn_root: Path) -> DobbyRunner:
    return DobbyRunner(
        prompts_root=ASSETS / "prompts",
        worker_schema_path=ASSETS / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(ASSETS),
    )


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


# --------------------------------------------------------------- strict parse
def _worker_payload(**overrides) -> str:
    import json

    base = {
        "summary": "did the thing",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }
    base.update(overrides)
    return json.dumps(base)


@pytest.mark.parametrize(
    "field, loose_value",
    [
        ("refused", "false"),  # str -> bool
        ("refused", 0),  # int -> bool
        ("refused", 1),  # int -> bool
    ],
)
def test_worker_payload_parsing_is_strict(field: str, loose_value: object) -> None:
    """Kills `model_validate_json(..., strict=True)` -> `strict=False`.

    Worker output is a contract, and for a review child it is the only
    evidence Dobby trusts. Lax mode coerces types, so a payload that does not
    actually conform would be accepted and treated as a verified result.
    """
    payload = _worker_payload(**{field: loose_value})

    # The mutation is only meaningful if lax mode really would accept this.
    assert WorkerResult.model_validate_json(payload) is not None

    assert _strict_worker_result(payload) is None


def test_conforming_worker_payload_still_parses() -> None:
    result = _strict_worker_result(_worker_payload())
    assert result is not None
    assert result.completeness is Completeness.FULL


# --------------------------------------------- each role's MCP allowlist
@pytest.mark.parametrize(
    "tool, fetchaller, ghidra",
    [
        (ToolName.PLAN, True, False),
        (ToolName.RESEARCH, True, False),
        (ToolName.BRAINSTORM, True, False),
        (ToolName.BUILD, True, False),
        (ToolName.VALIDATE, False, False),
        (ToolName.REVIEW, False, False),
        (ToolName.REVERSE_ENGINEER, True, True),
    ],
)
def test_codex_integrations_follow_the_role_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: ToolName, fetchaller: bool, ghidra: bool
) -> None:
    """The prompt's integration flags must match the servers the command keeps.

    Every server is configured and enabled here, so a flag that reads True
    for a role whose allowlist omits the server would tell the worker to call
    a server Codex was told to turn off.
    """
    monkeypatch.setattr(runner_module, "mcp_server_is_enabled", lambda *a, **k: True)
    repo = _git_repo(tmp_path)
    runner = _runner(repo)

    spec = runner._resolve(tool, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="look"))

    assert spec.fetchaller_available is fetchaller
    assert spec.ghidra_available is ghidra


def test_a_disabled_codex_server_is_not_available_even_when_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "mcp_server_is_enabled", lambda *a, **k: False)
    repo = _git_repo(tmp_path)

    spec = _runner(repo)._resolve(
        ToolName.REVERSE_ENGINEER,
        InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="look"),
    )

    assert spec.fetchaller_available is False
    assert spec.ghidra_available is False


# ------------------------------------------------------ spawn-message parsing
@pytest.mark.parametrize(
    "ciphertext_length, expected",
    [(0, False), (15, False), (16, True), (17, False), (31, False), (32, True), (2944, True)],
)
def test_opaque_ciphertext_needs_whole_aes_blocks(ciphertext_length: int, expected: bool) -> None:
    """Kills `ciphertext_length > 0` -> `>= 0` and `% 16 == 0` -> `!= 0`.

    A Fernet token decodes to 57 bytes of framing (version, timestamp, IV,
    HMAC) around at least one 16-byte AES-CBC block. A token with framing but
    no ciphertext is not one.
    """
    token = _fernet_shaped_token(ciphertext_length)

    assert _looks_like_opaque_encrypted_message(token) is expected


@pytest.mark.parametrize("version, expected", [(0x80, True), (0x81, False), (0x00, False), (0x7F, False)])
def test_opaque_ciphertext_needs_the_fernet_version_byte(version: int, expected: bool) -> None:
    """Kills `token[:1] == b"\\x80"` -> `!=`."""
    assert _looks_like_opaque_encrypted_message(_fernet_shaped_token(version=version)) is expected


@pytest.mark.parametrize("ciphertext_length", [16, 17 * 16, 2944, 2976])
def test_opaque_ciphertext_accepts_padded_and_unpadded_tokens(ciphertext_length: int) -> None:
    """Both padding remainders, with and without their `=` characters."""
    padded = _fernet_shaped_token(ciphertext_length)
    unpadded = _fernet_shaped_token(ciphertext_length, padded=False)

    assert _looks_like_opaque_encrypted_message(padded) is True
    assert _looks_like_opaque_encrypted_message(unpadded) is True


@pytest.mark.parametrize(
    "message",
    [
        # Underscore-separated prose: the old character-class check accepted it.
        "Required_custom_agent_dobby_review_correctness_Assigned_lens_correctness_"
        "review_only_src_dobby_subagent_mcp_server_py_and_report_no_findings_at_all",
        "review-only-the-server-module-and-report-that-nothing-is-wrong-" * 3,
        # Base64url that is not Fernet-shaped.
        "A" * 128,
        "gAAAAAB" + "A" * 4000,
        # Out-of-class characters around an otherwise valid token.
        _fernet_shaped_token() + " ",
        " " + _fernet_shaped_token(),
        _fernet_shaped_token().replace("A", ".", 1),
        _fernet_shaped_token() + "=",  # three padding characters
        # Standard base64's `+` and `/` are not base64url.
        _fernet_shaped_token().replace("-", "+").replace("_", "/"),
        # A length that no base64 encoding has, so decoding raises.
        _fernet_shaped_token(padded=False)[:-1],
        "",
    ],
    ids=[
        "underscore-prose",
        "hyphen-prose",
        "zero-bytes",
        "fernet-prefix-only",
        "trailing-space",
        "leading-space",
        "dot",
        "excess-padding",
        "standard-alphabet",
        "impossible-length",
        "empty",
    ],
)
def test_opaque_ciphertext_rejects_what_is_not_a_fernet_token(message: str) -> None:
    """Kills both `return False` -> `return True` guards and `is None` -> `is not None`."""
    assert _looks_like_opaque_encrypted_message(message) is False


@pytest.mark.parametrize(
    "message",
    [
        "",  # no lines at all
        "role\nlens",  # only two lines: index 2 does not exist
        "role\nlens\nnot the prefix at all",  # third line lacks the prefix
        'role\nlens\nCanonical assignment JSON: ["not", "a", "dict"]',
        "role\nlens\nCanonical assignment JSON: {not json}",
    ],
)
def test_canonical_spawn_contract_rejects_malformed_messages(message: str) -> None:
    """Kills `len(lines) < 3` -> `<= 3` and the `or` -> `and` in the same guard.

    A parent that reshapes the spawn message must not be able to make the
    canonical-contract comparison silently unavailable.
    """
    assert _canonical_spawn_contract(message) is None


@pytest.mark.parametrize(
    "message",
    [
        # Exactly three lines. This is the only input that separates `< 3` from
        # `<= 3`: every shorter message is rejected by both, and every longer
        # one is accepted by both, so without this case the boundary is unpinned
        # and a mutation to `<= 3` would silently reject valid spawn messages.
        'role\nlens\nCanonical assignment JSON: {"task": "x"}',
        'role\nlens\nCanonical assignment JSON: {"task": "x"}\ntrailing prose',
    ],
)
def test_canonical_spawn_contract_accepts_the_real_shape(message: str) -> None:
    assert _canonical_spawn_contract(message) == ("role", "lens", {"task": "x"})


@pytest.mark.parametrize(
    "message",
    [
        "no digest here",
        # Two attestations: which one is authoritative is undefined, so neither is.
        "Canonical assignment SHA-256: " + "a" * 64 + "\nCanonical assignment SHA-256: " + "b" * 64,
        "Canonical assignment SHA-256: " + "a" * 63,  # too short
        "Canonical assignment SHA-256: " + "a" * 65,  # too long
        "Canonical assignment SHA-256: " + "A" * 64,  # uppercase is not the canonical form
        "Canonical assignment SHA-256: " + "g" * 64,  # not hex
    ],
)
def test_assignment_digest_rejects_non_canonical_attestations(message: str) -> None:
    """Kills the `len(matches) != 1 or re.fullmatch(...) is None` guard.

    The digest identifies which assignment a child attested to. Accepting two
    of them, or a non-hex string, would let a crafted message satisfy the
    attestation check.
    """
    assert _assignment_digest_from_message(message) is None


def test_assignment_digest_accepts_exactly_one_canonical_attestation() -> None:
    digest = "0123456789abcdef" * 4
    assert _assignment_digest_from_message(
        f"line\nCanonical assignment SHA-256: {digest}\nmore"
    ) == digest


# ------------------------------------------------------------- sandbox roots
def test_repo_root_is_not_passed_as_an_extra_add_dir(tmp_path: Path) -> None:
    """Kills `if extra_root != spec.repo_root:` -> `==`.

    The repo root is already the sandbox cwd. Inverting this both drops the
    genuinely extra writable roots and re-adds the repo, so the child's
    writable set stops matching what Dobby resolved.
    """
    repo = _git_repo(tmp_path)
    extra = tmp_path / "extra"
    extra.mkdir()
    runner = _runner(repo)
    spec = runner._resolve(
        ToolName.BUILD,
        InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="build", extra_roots=[str(extra)]),
    )

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        review_agent_assets_root(ASSETS),
    )
    added = [
        command.argv[i + 1]
        for i, token in enumerate(command.argv)
        if token == "--add-dir"
    ]

    assert str(spec.repo_root) not in added
    assert str(extra.resolve()) in added


# ------------------------------------------------------------ git worktree
@pytest.mark.parametrize(
    "returncode, stdout, expected",
    [
        (0, "/repo\n", Path("/repo")),
        (1, "/repo\n", None),  # git failed; its stdout must not be trusted
        (0, "\n", None),
        (128, "", None),
    ],
)
def test_the_worktree_top_level_requires_both_success_and_a_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    expected: Path | None,
) -> None:
    class _Result:
        pass

    def fake_run(*args, **kwargs):
        result = _Result()
        result.returncode = returncode
        result.stdout = stdout
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert git_worktree_top_level(tmp_path) == expected


# ------------------------------------------------------- assignment fan-out
@pytest.mark.parametrize(
    "agents, expect_assignments",
    [
        ([], False),
        ([ReviewAgent.SECURITY], False),
        ([ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS], True),
    ],
)
def test_out_of_band_assignments_only_for_real_fan_out(
    tmp_path: Path, agents: list[ReviewAgent], expect_assignments: bool
) -> None:
    """Kills `if len(definitions) <= 1:` -> `< 1`.

    With `< 1`, a single-lens review would build a per-run agent definition for
    a direct (non-orchestrated) run, writing the caller's prompt and context
    into a child runtime that direct review never launches.
    """
    loader = PromptLoader(ASSETS / "prompts")
    assignments = loader.review_subagent_assignments(
        request=InvocationRequest(repo_root=str(tmp_path), provider="codex", model="gpt-6.1-sol", prompt="review", agents=agents, timeout_seconds=1200),
        repo_root=tmp_path,
        sandbox_roots=[tmp_path],
        advisory_read_only_roots=[],
        fetchaller_available=False,
        ghidra_available=False,
    )

    assert bool(assignments) is expect_assignments


# ============================================================ round two
# A second mutation pass over the committed suite surfaced these. Same rule as
# above: each test names the mutant it kills.


# --------------------------------------------------------- model defaults
def test_danger_defaults_to_false() -> None:
    """Kills `danger: bool = False` -> `True`.

    `danger` is what selects the `danger-full-access` sandbox. Every caller
    that omits it must get the safe value, and nothing asserted that: flipping
    the default passed the entire suite while silently removing sandboxing
    from every run.
    """
    assert InvocationRequest(repo_root="/repo", provider="codex", model="gpt-6.1-sol", prompt="p").danger is False

    repo = Path("/tmp")
    del repo  # the default matters even before any path resolution
    from dobby_subagent_mcp.models import ResolvedInvocation

    assert "danger" in InvocationRequest.model_fields
    assert InvocationRequest.model_fields["danger"].default is False
    assert ResolvedInvocation.model_fields["fetchaller_available"].default is False
    assert ResolvedInvocation.model_fields["ghidra_available"].default is False


def test_danger_default_produces_a_sandboxed_command(tmp_path: Path) -> None:
    """The safe default must reach the actual codex invocation, not just the model."""
    repo = _git_repo(tmp_path)
    runner = _runner(repo)
    spec = runner._resolve(ToolName.BUILD, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="build"))

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        review_agent_assets_root(ASSETS),
    )

    # Sandboxed through the run's own permission profile; any `-s` would make
    # Codex ignore it.
    assert "-s" not in command.argv
    assert f'default_permissions="dobby_{spec.artifacts.run_dir.name}"' in command.argv
    assert "danger-full-access" not in command.argv


@pytest.mark.parametrize(
    "model_name, field, expected",
    [
        ("WorkerResult", "refused", False),
        ("FileDiff", "truncated", False),
        ("ToolResponse", "raw_output_available", True),
    ],
)
def test_response_contract_defaults(model_name: str, field: str, expected: bool) -> None:
    """Kills the bool-default flips on the caller-visible response contract."""
    from dobby_subagent_mcp import models as models_module

    model = getattr(models_module, model_name)
    assert model.model_fields[field].default is expected


# ------------------------------------------------- persisted artifact aliases
def test_file_diffs_are_persisted_under_their_camelCase_aliases(tmp_path: Path) -> None:
    """`FileDiff` is the one model with aliases, so `by_alias` in `_persist` is
    not cosmetic: without it `result.json` carries `old_text`/`new_text` instead
    of the documented `oldText`/`newText`, silently breaking the ACP consumers
    that read the artifact."""
    from types import SimpleNamespace

    from dobby_subagent_mcp.models import FileDiff, ToolResponse
    from dobby_subagent_mcp.paths import create_run_artifacts

    artifacts = create_run_artifacts(tmp_path)
    response = ToolResponse(
        provider="codex",
        task_id=artifacts.run_dir.name,
        tool=ToolName.BUILD,
        status="success",
        summary="ok",
        completeness="full",
        model="m",
        reasoning_effort="high",
        artifact_paths={},
        repo_root=str(tmp_path),
        file_diffs=[FileDiff(path="a.py", old_text="a", new_text="b")],
    )

    runner_module._persist(SimpleNamespace(artifacts=artifacts, launch_warnings=[]), response)  # type: ignore[arg-type]

    persisted = json.loads(artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted["file_diffs"] == [{"path": "a.py", "oldText": "a", "newText": "b", "truncated": False}]
    assert ToolResponse.model_validate(persisted) == response


def test_the_failed_result_written_after_a_write_error_keeps_the_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from dobby_subagent_mcp.models import FileDiff, ToolResponse
    from dobby_subagent_mcp.paths import create_run_artifacts

    artifacts = create_run_artifacts(tmp_path)
    response = ToolResponse(
        provider="codex",
        task_id=artifacts.run_dir.name,
        tool=ToolName.BUILD,
        status="success",
        summary="ok",
        completeness="full",
        model="m",
        reasoning_effort="high",
        artifact_paths={},
        repo_root=str(tmp_path),
        file_diffs=[FileDiff(path="a.py", old_text="a", new_text="b")],
    )
    real_write = runner_module.write_run_artifact_json
    attempts: list[object] = []

    def fails_once(artifacts_arg, path, payload):  # type: ignore[no-untyped-def]
        attempts.append(payload)
        if len(attempts) == 1:
            raise OSError("disk full")
        real_write(artifacts_arg, path, payload)

    monkeypatch.setattr(runner_module, "write_run_artifact_json", fails_once)

    failed = runner_module._persist(SimpleNamespace(artifacts=artifacts, launch_warnings=[]), response)  # type: ignore[arg-type]

    assert len(attempts) == 2
    persisted = json.loads(artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted["summary"] == "Could not write result.json: disk full"
    assert persisted["file_diffs"] == [{"path": "a.py", "oldText": "a", "newText": "b", "truncated": False}]
    assert ToolResponse.model_validate(persisted) == failed


def test_a_recorded_last_message_satisfies_the_worker_contract_it_stands_in_for(tmp_path: Path) -> None:
    """agy writes no last_message.txt, so Dobby records the result itself; with
    file diffs it must still parse under the strict ``oldText``/``newText`` contract."""
    from dobby_subagent_mcp.models import FileDiff
    from dobby_subagent_mcp.paths import create_run_artifacts
    from dobby_subagent_mcp.result_contract import write_salvage_last_message

    artifacts = create_run_artifacts(tmp_path)
    result = WorkerResult(
        summary="built it",
        completeness=Completeness.FULL,
        important_facts=[],
        next_steps=[],
        files_changed=["a.py"],
        warnings=[],
        file_diffs=[FileDiff(path="a.py", old_text="old\n", new_text="new\n")],
    )

    write_salvage_last_message(artifacts, result)

    assert _strict_worker_result(artifacts.last_message_txt.read_text(encoding="utf-8")) == result


# ------------------------------------------------------- MCP disable overrides
def test_every_configured_mcp_server_is_disabled_for_review(tmp_path: Path) -> None:
    """Kills `not isinstance(server_name, str) or server_name in seen` -> `and`.

    Review runs must disable every inherited MCP server. With `and`, a name
    already seen is emitted again rather than skipped, so the dedupe that keeps
    the override list bounded stops working.
    """
    from dobby_subagent_mcp.backends.codex.command import _mcp_disable_overrides

    home = tmp_path / "config.toml"
    home.write_text(
        "[mcp_servers.fetchaller]\ncommand = 'x'\n"
        "[mcp_servers.ghidra]\ncommand = 'y'\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    # The repo-level config redeclares `fetchaller`. Overrides are collected
    # from both files, so this is what actually exercises the `seen` dedupe;
    # two distinct names in a single file never reach it.
    (repo / ".codex").mkdir(parents=True)
    (repo / ".codex" / "config.toml").write_text(
        "[mcp_servers.fetchaller]\ncommand = 'z'\n", encoding="utf-8"
    )

    overrides = _mcp_disable_overrides(repo, home_config_path=home, allowed=())

    # Exactly one entry per server, the first config's: no duplicates.
    assert overrides == [
        'mcp_servers={"fetchaller"={enabled=false,command="x"},"ghidra"={enabled=false,command="y"}}'
    ]


def test_mcp_server_name_needing_quoting_is_still_disabled(tmp_path: Path) -> None:
    """A server name that is not a bare TOML key must still be disabled safely."""
    from dobby_subagent_mcp.backends.codex.command import _mcp_disable_overrides

    home = tmp_path / "config.toml"
    home.write_text('["my server.v2"]\n', encoding="utf-8")
    home.write_text(
        '[mcp_servers."my server.v2"]\ncommand = "x"\n', encoding="utf-8"
    )
    repo = tmp_path / "repo"
    repo.mkdir()

    overrides = _mcp_disable_overrides(repo, home_config_path=home, allowed=())

    # One inline table: `-c` splits a dotted key on every dot, quoted or not.
    assert overrides == ['mcp_servers={"my server.v2"={enabled=false,command="x"}}']


# ------------------------------------------- quarantine diagnostics accuracy
def _healthy_evidence(**overrides):
    """Evidence for a lens that did everything right."""
    from dobby_subagent_mcp.backends.codex.rollouts import ReviewRolloutAgentEvidence

    base = dict(
        review_agent="correctness",
        task_name="dobby_review_correctness",
        agent_role="dobby_review_correctness",
        spawn_attempt_count=1,
        # A 0.164+ v2 child: no started event, identified by its spawn output.
        started_count=0,
        child_thread_ids=("child-1",),
        child_roles=("dobby_review_correctness",),
        child_multi_agent_versions=("v2",),
        started_thread_ids=(),
        spawn_output_task_names=("/root/dobby_review_correctness",),
        delivered_count=1,
        terminal_event_count=1,
        child_result=WorkerResult.model_validate_json(_worker_payload()),
    )
    base.update(overrides)
    return ReviewRolloutAgentEvidence(**base)


def test_healthy_evidence_produces_no_issues() -> None:
    """Control: without this, every case below could pass for the wrong reason."""
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues

    issues = _rollout_validation_issues(_healthy_evidence())
    assert not issues.integrity
    assert not issues.coverage


@pytest.mark.parametrize("mode", [("unknown",), ("disabled",), (None,), ("v2", "v2")])
def test_review_child_identity_rejects_every_mode_but_one_v2_child(mode) -> None:
    """codex-cli 0.147's ``disabled`` child mode is no longer accepted either."""
    from dobby_subagent_mcp.models import ReviewAgentExecutionStatus

    evidence = _healthy_evidence(child_multi_agent_versions=mode)

    assert evidence.child_identity_valid is False
    assert evidence.observed_status == ReviewAgentExecutionStatus.FAILED


def test_v2_identity_and_spawn_output_diagnostics() -> None:
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues

    valid = _healthy_evidence()
    assert valid.child_identity_valid
    assert not _rollout_validation_issues(valid).integrity

    wrong_output = _healthy_evidence(spawn_output_task_names=("/root/other",))
    assert wrong_output.child_identity_valid is False
    issues = _rollout_validation_issues(wrong_output)
    assert any("spawn output did not match its child path" in issue for issue in issues.integrity)


@pytest.mark.parametrize(
    "started_count, started_thread_ids, valid",
    [(0, (), True), (1, ("child-1",), True), (1, ("other",), False), (2, ("child-1", "child-1"), False)],
)
def test_a_v2_started_event_is_optional_but_must_name_the_child(started_count, started_thread_ids, valid) -> None:
    evidence = _healthy_evidence(started_count=started_count, started_thread_ids=started_thread_ids)

    assert evidence.child_identity_valid is valid


def test_started_event_diagnostics_do_not_invent_missing_evidence() -> None:
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues

    def detail(**overrides):
        issues = _rollout_validation_issues(_healthy_evidence(child_result=None, **overrides))
        return " ".join((*issues.integrity, *issues.coverage))

    assert "started_events" not in detail(started_count=0)
    assert "started_events" not in detail(started_count=1, started_thread_ids=("child-1",))
    assert detail(started_count=2, started_thread_ids=("child-1",)).count("started_events=2") == 1
    assert "started_child_thread_match=false" not in detail(started_count=0, started_thread_ids=())


def _started_but_never_wrote_a_session(**overrides):
    """A lens Codex logged as started whose child session never appeared."""
    base = dict(
        started_count=1,
        started_thread_ids=("child-1",),
        child_thread_ids=(),
        child_roles=(),
        child_multi_agent_versions=(),
        delivered_count=0,
        terminal_event_count=0,
        child_result=None,
    )
    base.update(overrides)
    return _healthy_evidence(**base)


@pytest.mark.parametrize("started_thread_ids", [("child-1",), ("unknown-thread",), (None,)])
def test_a_start_with_no_child_session_is_coverage_loss(started_thread_ids) -> None:
    """A start record names a thread; with no session there is nothing it contradicts.

    The run can end after Codex logs a child's start and before that child's
    rollout holds anything. The lens did not deliver, which costs only its own
    slot, so it must not invalidate the manifest for the lenses that did.
    """
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues
    from dobby_subagent_mcp.models import ReviewAgentExecutionStatus

    evidence = _started_but_never_wrote_a_session(started_thread_ids=started_thread_ids)
    issues = _rollout_validation_issues(evidence)

    assert evidence.start_contradicts_child_session is False
    assert evidence.observed_status == ReviewAgentExecutionStatus.FAILED
    assert issues.integrity == []
    assert issues.coverage == [
        "dobby_review_correctness delivered no usable review result (child_sessions=0, "
        "expected_child_role=false, verified_child_identity=false, final_deliveries=0, "
        "terminal_events=0, matching_terminal_result=false)"
    ]


@pytest.mark.parametrize(
    "child_thread_ids, started_thread_ids, contradicts",
    [
        ((), (), False),
        ((), ("child-1",), False),
        (("child-1",), (), False),
        (("child-1",), ("child-1",), False),
        (("child-1",), ("other",), True),
        (("child-1",), (None,), True),
        (("child-1", "child-2"), ("child-1",), True),
    ],
)
def test_only_an_existing_child_session_can_contradict_a_start(
    child_thread_ids, started_thread_ids, contradicts
) -> None:
    """Pins each term of `child_thread_ids and started_thread_ids and !=`."""
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues

    evidence = _healthy_evidence(
        child_thread_ids=child_thread_ids,
        started_count=len(started_thread_ids),
        started_thread_ids=started_thread_ids,
    )
    issues = _rollout_validation_issues(evidence)
    mismatch = "dobby_review_correctness started-event thread ids do not match its child session"

    assert evidence.start_contradicts_child_session is contradicts
    assert (mismatch in issues.integrity) is contradicts
    rendered = " ".join(issues.coverage)
    assert ("started_child_thread_match=false" in rendered) is contradicts


@pytest.mark.parametrize(
    "overrides, expected_token",
    [
        ({"spawn_attempt_count": 0}, "spawn_attempts=0"),
        ({"started_count": 2}, "started_events=2"),
        ({"child_thread_ids": ()}, "child_sessions=0"),
        ({"started_thread_ids": ("other",)}, "started_child_thread_match=false"),
        ({"child_roles": ("wrong_role",)}, "expected_child_role=false"),
        ({"child_multi_agent_versions": ("disabled",)}, "verified_child_identity=false"),
        ({"delivered_count": 0}, "final_deliveries=0"),
        ({"terminal_event_count": 0}, "terminal_events=0"),
        ({"child_result": None}, "matching_terminal_result=false"),
    ],
)
def test_quarantine_message_names_the_evidence_that_failed(
    overrides: dict, expected_token: str
) -> None:
    """Kills the `!= 1` / `is None` comparisons that build `missing_or_mismatched`.

    These do not change the verdict — `observed_status` decides that
    independently — so a wrong one produces a *misleading* explanation rather
    than a wrong result. That still matters: when a review is quarantined the
    rollouts proving why are deleted moments later, so this string can be the
    only surviving account of the cause.
    """
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues

    issues = _rollout_validation_issues(_healthy_evidence(**overrides))

    rendered = " ".join(issues.integrity) + " " + " ".join(issues.coverage)
    assert expected_token in rendered, rendered


# ------------------------------------------- child mutation-claim extraction
@pytest.mark.parametrize(
    "payload",
    ["not json at all", '"a bare string"', "[1, 2, 3]", "null"],
)
def test_unusable_child_payload_claims_no_file_diffs(payload: str) -> None:
    """Kills `return (), False` -> `return (), True`.

    A child payload that cannot be read is not evidence that the child wrote
    files. Claiming it did turns an unparseable result into a *file mutation*
    integrity failure, which excludes the lens for the wrong reason.
    """
    from dobby_subagent_mcp.review_common import child_reported_mutations as _child_reported_mutations

    assert _child_reported_mutations(payload) == ((), False)


def test_child_mutation_paths_ignore_non_string_entries() -> None:
    """Kills `isinstance(path, str) and path` -> `or`.

    With `or`, a non-string entry (or an empty string) is admitted and later
    rendered into the integrity message as a claimed mutated path.
    """
    from dobby_subagent_mcp.review_common import child_reported_mutations as _child_reported_mutations

    import json as _json

    payload = _json.dumps(
        {"files_changed": ["real.py", "", None, 7, {"nested": 1}, "also_real.py"]}
    )
    paths, has_file_diffs = _child_reported_mutations(payload)

    assert paths == ("real.py", "also_real.py")
    assert has_file_diffs is False


def test_child_file_diffs_are_detected_and_their_paths_extracted() -> None:
    import json as _json

    from dobby_subagent_mcp.review_common import child_reported_mutations as _child_reported_mutations

    paths, has_file_diffs = _child_reported_mutations(
        _json.dumps({"file_diffs": [{"path": "touched.py"}, {"no_path": 1}]})
    )

    assert has_file_diffs is True
    assert paths == ("touched.py",)

    # An empty list is not a claim.
    assert _child_reported_mutations(_json.dumps({"file_diffs": []}))[1] is False


def test_strict_parse_rejects_a_malformed_file_diff_entry() -> None:
    """Kills `not isinstance(file_diffs, list) or any(...)` -> `and`.

    With `and`, a *list* of malformed entries short-circuits to False and the
    payload is accepted, so a child result carrying diffs that do not match the
    published FileDiff shape would be treated as verified.
    """
    import json as _json

    base = _json.loads(_worker_payload())
    base["file_diffs"] = [{"path": "a.py"}]  # missing oldText/newText/truncated

    assert _strict_worker_result(_json.dumps(base)) is None

    base["file_diffs"] = [
        {"path": "a.py", "oldText": None, "newText": "x", "truncated": False}
    ]
    assert _strict_worker_result(_json.dumps(base)) is not None


def test_spawn_message_must_not_be_blank() -> None:
    """Kills `not isinstance(message, str) or not message.strip()` -> `and`."""
    from dobby_subagent_mcp.review_agents import selected_review_agent_definitions
    from dobby_subagent_mcp.backends.codex.rollouts import _spawn_contract_validation_issues

    definition = selected_review_agent_definitions(
        [ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY]
    )[0]
    arguments = {
        "task_name": definition.codex_name,
        "agent_type": definition.codex_name,
        "fork_turns": "none",
        "message": "   ",
    }

    issues = _spawn_contract_validation_issues(arguments, definition, "expected", None)

    assert any("spawn message was empty" in issue for issue in issues)
