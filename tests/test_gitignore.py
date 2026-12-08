from pathlib import Path

import pytest

from dobby_subagent_mcp.gitignore import ensure_dobby_ignored
from dobby_subagent_mcp.paths import PathResolutionError


def test_gitignore_readonly_and_missing_entry_reports_a_clear_cause(
    tmp_path: Path,
) -> None:
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("coverage-html/\n", encoding="utf-8")
    gitignore.chmod(0o444)
    try:
        with pytest.raises(PathResolutionError, match="not writable"):
            ensure_dobby_ignored(tmp_path)
    finally:
        gitignore.chmod(0o644)
