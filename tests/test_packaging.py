import os
from pathlib import Path
import subprocess
import tarfile
import tomllib
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
PROJECT_NAME = PYPROJECT["project"]["name"]
DIST_BASENAME = PROJECT_NAME.replace("-", "_")
VERSION = PYPROJECT["project"]["version"]


def _build_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    out_dir = tmp_path / "dist"
    cache_dir = tmp_path / "uv-cache"
    env = os.environ.copy()
    env["UV_CACHE_DIR"] = str(cache_dir)
    subprocess.run(
        ["uv", "build", "--offline", "--no-build-isolation", "--out-dir", str(out_dir)],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    wheel = out_dir / f"{DIST_BASENAME}-{VERSION}-py3-none-any.whl"
    sdist = out_dir / f"{DIST_BASENAME}-{VERSION}.tar.gz"
    return wheel, sdist


def test_package_tree_contains_no_ds_store_files() -> None:
    package_root = REPO_ROOT / "src" / "dobby_subagent_mcp"
    assert list(package_root.rglob(".DS_Store")) == []


def test_built_distributions_include_runtime_assets_and_metadata(tmp_path: Path) -> None:
    wheel, sdist = _build_artifacts(tmp_path)

    wheel_expected_paths = {
        "dobby_subagent_mcp/_version.py",
        "dobby_subagent_mcp/background_runs.py",
        "dobby_subagent_mcp/snapshot_worker.py",
        "dobby_subagent_mcp/retained_sessions.py",
        "dobby_subagent_mcp/assets/prompts/review-single.md",
        "dobby_subagent_mcp/assets/prompts/validate.md",
        "dobby_subagent_mcp/assets/prompts/follow-up.md",
        "dobby_subagent_mcp/assets/codex_agents/review-security.toml",
        "dobby_subagent_mcp/assets/schemas/worker-output.schema.json",
    }
    sdist_prefix = f"{DIST_BASENAME}-{VERSION}"
    sdist_expected_paths = {
        f"{sdist_prefix}/AGENTS.md",
        f"{sdist_prefix}/CHANGELOG.md",
        f"{sdist_prefix}/README.md",
        f"{sdist_prefix}/pyproject.toml",
        f"{sdist_prefix}/scripts/check_release_tag.py",
        f"{sdist_prefix}/src/dobby_subagent_mcp/background_runs.py",
        f"{sdist_prefix}/src/dobby_subagent_mcp/snapshot_worker.py",
        f"{sdist_prefix}/src/dobby_subagent_mcp/assets/prompts/review-single.md",
        f"{sdist_prefix}/src/dobby_subagent_mcp/assets/prompts/validate.md",
        f"{sdist_prefix}/src/dobby_subagent_mcp/assets/prompts/follow-up.md",
        f"{sdist_prefix}/src/dobby_subagent_mcp/assets/codex_agents/review-security.toml",
        f"{sdist_prefix}/tests/fixtures/codex-0.171-exec-jsonl/PROVENANCE.md",
        f"{sdist_prefix}/tests/fixtures/codex-0.171-exec-jsonl/events.jsonl",
        f"{sdist_prefix}/tests/fixtures/codex-0.171-v2-review/README.md",
        f"{sdist_prefix}/tests/fixtures/codex-0.171-v2-review/expected_spawn_messages.json",
        f"{sdist_prefix}/tests/fixtures/codex-0.171-v2-review/root-turn-completed.jsonl",
        f"{sdist_prefix}/tests/fixtures/codex-0.171-v2-review/sessions/2026/12/04/"
        "rollout-2026-12-04T01-26-02-01a23fbb-30f2-7521-92ee-7886ceb2d80f.jsonl",
        f"{sdist_prefix}/tests/test_codex_v2_compatibility.py",
    }

    with zipfile.ZipFile(wheel) as archive:
        wheel_paths = set(archive.namelist())
        assert wheel_expected_paths <= wheel_paths

        metadata = archive.read(f"{DIST_BASENAME}-{VERSION}.dist-info/METADATA").decode("utf-8")
        entry_points = archive.read(f"{DIST_BASENAME}-{VERSION}.dist-info/entry_points.txt").decode("utf-8")

    assert "Project-URL: Homepage, https://github.com/Averyy/dobby-subagent-mcp" in metadata
    assert "Project-URL: Repository, https://github.com/Averyy/dobby-subagent-mcp" in metadata
    assert "Project-URL: Issues, https://github.com/Averyy/dobby-subagent-mcp/issues" in metadata
    assert "Classifier: Development Status :: 3 - Alpha" in metadata
    assert "Classifier: Environment :: Console" in metadata
    assert f"Version: {VERSION}" in metadata
    assert "# Dobby Subagent MCP" in metadata
    assert "dobby-subagent-mcp = dobby_subagent_mcp.server:main" in entry_points

    with tarfile.open(sdist, "r:gz") as archive:
        sdist_paths = set(archive.getnames())

    assert sdist_expected_paths <= sdist_paths
