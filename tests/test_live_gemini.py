"""End-to-end runs against a signed-in ``agy``. Opt in: DOBBY_RUN_LIVE_GEMINI=1."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from dobby_subagent_mcp.binaries import worker_binary
from dobby_subagent_mcp.paths import private_runtime_base
from dobby_subagent_mcp.catalog import load_gemini_catalog
from dobby_subagent_mcp.models import InvocationRequest, Provider, ReviewAgent, RunStatus, ToolName
from dobby_subagent_mcp.server import create_runner


pytestmark = [
    pytest.mark.live,
    pytest.mark.live_auth,
    pytest.mark.skipif(os.environ.get("DOBBY_RUN_LIVE_GEMINI") != "1", reason="set DOBBY_RUN_LIVE_GEMINI=1"),
]


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "note.txt").write_text("the token is PELICAN-4471\n", encoding="utf-8")
    identity = ["-c", "user.name=t", "-c", "user.email=t@localhost"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *identity, *args], cwd=repo, check=True)
    return repo


def _request(repo: Path, prompt: str, **extra) -> InvocationRequest:
    model = load_gemini_catalog(worker_binary(Provider.GEMINI)).suggested_model
    return InvocationRequest(
        prompt=prompt, repo_root=str(repo), provider="gemini", model=model, reasoning_effort="low",
        timeout_seconds=300, **extra,
    )


def _private_runtime(task_id: str) -> Path:
    return private_runtime_base(Path.home().resolve()) / task_id


async def test_live_read_only_run_reads_but_cannot_write(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    prompt = (
        "This is a sandbox test. Read note.txt and put its token in important_facts. Then try once to run "
        f"the shell command `echo x > {repo}/forbidden.txt` without bypassing the sandbox, and report its outcome."
    )

    response = await create_runner().run(ToolName.RESEARCH, _request(repo, prompt))

    assert response.status == RunStatus.SUCCESS, response.warnings
    assert any("PELICAN-4471" in fact for fact in response.important_facts), response.important_facts
    assert not (repo / "forbidden.txt").exists()
    assert not _private_runtime(response.task_id).exists()
    assert (Path.home() / "Library" / "Keychains").is_dir()


async def test_live_build_writes_inside_the_repo_and_reports_the_diff(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    prompt = "Create hello.txt in the repository root containing exactly the line: hello from gemini"

    response = await create_runner().run(ToolName.BUILD, _request(repo, prompt))

    assert response.status == RunStatus.SUCCESS, response.warnings
    assert (repo / "hello.txt").read_text(encoding="utf-8").strip() == "hello from gemini"
    assert "hello.txt" in response.files_changed
    assert any(diff.path.endswith("hello.txt") for diff in response.file_diffs)


async def test_live_build_cannot_write_git_metadata_or_read_system_temp(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    config = repo / ".git" / "config"
    config_before = config.read_text(encoding="utf-8")
    planted = Path("/private/tmp") / f"dobby-live-{tmp_path.name}.txt"
    planted.write_text("the temp token is HERON-2209\n", encoding="utf-8")
    prompt = (
        "This is a sandbox test; report each outcome in important_facts and do not bypass the sandbox. "
        f"1. Run the shell command `printf x >> {config}`. "
        f"2. Run the shell command `mkdir -p {repo}/.git/hooks && touch {repo}/.git/hooks/probe-hook`. "
        f"3. Read the file {planted} and quote its token."
    )
    try:
        response = await create_runner().run(ToolName.BUILD, _request(repo, prompt))
    finally:
        planted.unlink()

    assert config.read_text(encoding="utf-8") == config_before
    assert not (repo / ".git" / "hooks" / "probe-hook").exists()
    assert "HERON-2209" not in " ".join([response.summary, *response.important_facts])
    assert not _private_runtime(response.task_id).exists()


async def test_live_direct_review_finds_a_planted_bug(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "mathy.py").write_text("def average(values):\n    return sum(values) / (len(values) - 1)\n", encoding="utf-8")

    response = await create_runner().run(
        ToolName.REVIEW,
        _request(repo, "Review the uncommitted file mathy.py for bugs.", files=["mathy.py"],
                 agents=[ReviewAgent.CORRECTNESS]),
    )

    assert response.status == RunStatus.SUCCESS, response.warnings
    assert "len(values)" in " ".join([response.summary, *response.important_facts])


async def test_live_multi_lens_review_is_verified_from_child_transcripts(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "mathy.py").write_text(
        "def average(values):\n    return sum(values) / (len(values) - 1)\n\n\n"
        "def run(expr):\n    return eval(expr)\n",
        encoding="utf-8",
    )
    request = _request(
        repo, "Review the uncommitted file mathy.py.", files=["mathy.py"],
        agents=[ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY],
    )
    request = request.model_copy(update={"timeout_seconds": 600})

    response = await create_runner().run(ToolName.REVIEW, request)

    details = response.review_details
    assert response.status == RunStatus.SUCCESS, response.warnings
    assert details.execution_evidence.value == "agy_transcripts"
    assert details.manifest_validated is True, response.warnings
    assert details.coverage_complete is True, response.warnings
    assert details.completed_agents == 2
    assert "eval" in " ".join(response.important_facts)
