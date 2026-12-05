import os
from pathlib import Path
import tracemalloc

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp.gitignore import GITIGNORE_MAX_BYTES, ensure_dobby_ignored
from dobby_subagent_mcp.paths import PathResolutionError


def test_gitignore_appends_dobby_entry_once(tmp_path: Path) -> None:
    repo_root = tmp_path
    gitignore = repo_root / ".gitignore"
    gitignore.write_text("node_modules/\n", encoding="utf-8")

    assert ensure_dobby_ignored(repo_root) is True
    assert ensure_dobby_ignored(repo_root) is False

    lines = gitignore.read_text(encoding="utf-8").splitlines()
    assert lines[-1] == ".dobby/"
    assert lines.count(".dobby/") == 1


def test_gitignore_rejects_symlinked_gitignore(tmp_path: Path) -> None:
    external = tmp_path / "outside.txt"
    external.write_text("", encoding="utf-8")
    (tmp_path / ".gitignore").symlink_to(external)

    with pytest.raises(PathResolutionError, match="symlinked \\.gitignore"):
        ensure_dobby_ignored(tmp_path)


def test_gitignore_rejects_multiply_linked_gitignore(tmp_path: Path) -> None:
    external = tmp_path / "outside.txt"
    external.write_text("", encoding="utf-8")
    (tmp_path / ".gitignore").hardlink_to(external)

    with pytest.raises(PathResolutionError, match="multiply-linked \\.gitignore"):
        ensure_dobby_ignored(tmp_path)


def test_gitignore_guards_survive_a_swap_after_the_check(tmp_path: Path) -> None:
    """The refusals must bind the opened file, not the pathname.

    Checking the path and then reopening it to append leaves a window in which
    the target can be replaced, so the append would follow a symlink the guard
    had just refused.
    """
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("coverage-html/\n", encoding="utf-8")

    real_fstat = os.fstat
    real_stat = os.stat

    swapped = False

    def swap() -> None:
        # Stand in for a racing process: replace the path with a symlink right
        # after it has been inspected. Uses no stat call of its own, since
        # os.stat is patched below.
        nonlocal swapped
        if swapped:
            return
        swapped = True
        gitignore.unlink()
        gitignore.symlink_to(outside)

    def swap_then_fstat(fileno):  # type: ignore[no-untyped-def]
        swap()
        return real_fstat(fileno)

    def swap_then_stat(target, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = real_stat(target, *args, **kwargs)
        swap()
        return result

    # Hook whichever call the implementation uses to inspect the file, so the
    # swap lands in the window between inspection and write either way.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.gitignore.os.fstat", swap_then_fstat)
    monkeypatch.setattr("dobby_subagent_mcp.gitignore.os.stat", swap_then_stat)
    try:
        assert ensure_dobby_ignored(tmp_path) is True
    finally:
        monkeypatch.undo()

    # The entry landed in the originally opened file, never in the swap target.
    contents = outside.read_text(encoding="utf-8")
    assert "secret" in contents
    assert ".dobby/" not in contents


def test_gitignore_creates_the_file_when_absent(tmp_path: Path) -> None:
    assert not (tmp_path / ".gitignore").exists()

    assert ensure_dobby_ignored(tmp_path) is True

    assert (tmp_path / ".gitignore").read_text(encoding="utf-8") == ".dobby/\n"
    assert ensure_dobby_ignored(tmp_path) is False


def test_gitignore_rejects_a_directory(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").mkdir()

    with pytest.raises(PathResolutionError, match="not a regular file"):
        ensure_dobby_ignored(tmp_path)


def test_gitignore_append_does_not_insert_a_blank_line(tmp_path: Path) -> None:
    """A file already ending in one newline is terminated; do not add another."""
    (tmp_path / ".gitignore").write_text("target/\n", encoding="utf-8")

    assert ensure_dobby_ignored(tmp_path) is True

    assert (tmp_path / ".gitignore").read_text(encoding="utf-8") == (
        "target/\n.dobby/\n"
    )


def test_gitignore_append_terminates_a_file_without_a_trailing_newline(
    tmp_path: Path,
) -> None:
    (tmp_path / ".gitignore").write_text("target/", encoding="utf-8")

    assert ensure_dobby_ignored(tmp_path) is True

    assert (tmp_path / ".gitignore").read_text(encoding="utf-8") == (
        "target/\n.dobby/\n"
    )


def test_gitignore_does_not_accept_an_indented_pattern_as_the_entry(
    tmp_path: Path,
) -> None:
    """Leading whitespace is significant, so ` .dobby/` ignores nothing."""
    (tmp_path / ".gitignore").write_text(" .dobby/\n", encoding="utf-8")

    assert ensure_dobby_ignored(tmp_path) is True

    contents = (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert contents == " .dobby/\n.dobby/\n"


def test_gitignore_append_survives_a_concurrent_append(tmp_path: Path) -> None:
    """Another process appending must not be overwritten.

    Positioning at end of file and then writing can be overtaken by a
    concurrent append; O_APPEND makes each write land atomically at the real
    end, and .gitignore is shared with the user's own tooling.
    """
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("target/\n", encoding="utf-8")

    real_open = os.open
    seen_flags: list[int] = []

    def record_flags(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    real_fstat = os.fstat
    raced = False

    def append_then_fstat(fileno):  # type: ignore[no-untyped-def]
        nonlocal raced
        if not raced:
            raced = True
            with open(gitignore, "a", encoding="utf-8") as other:
                other.write("from-another-process/\n")
        return real_fstat(fileno)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.gitignore.os.open", record_flags)
    monkeypatch.setattr("dobby_subagent_mcp.gitignore.os.fstat", append_then_fstat)
    try:
        assert ensure_dobby_ignored(tmp_path) is True
    finally:
        monkeypatch.undo()

    # The guarantee is structural: O_APPEND makes every write land at the real
    # end of file, so no interleaving can be constructed that overwrites a
    # concurrent append. Asserting the flag is what actually discriminates —
    # a seek-to-EOF implementation passes the content check below by luck of
    # ordering.
    assert seen_flags, "os.open was not called"
    assert seen_flags[0] & os.O_APPEND, "gitignore is not opened for atomic append"

    contents = gitignore.read_text(encoding="utf-8")
    assert "from-another-process/" in contents, "concurrent append was overwritten"
    assert contents.rstrip("\n").endswith(".dobby/")


def test_gitignore_refuses_symlink_without_o_nofollow(tmp_path: Path) -> None:
    """Platforms lacking O_NOFOLLOW (Windows) must still refuse a symlink.

    Referencing os.O_NOFOLLOW unconditionally also raised AttributeError there,
    which would have broken every mutating run on a platform the package
    advertises support for.
    """
    outside = tmp_path / "outside.txt"
    outside.write_text("", encoding="utf-8")
    (tmp_path / ".gitignore").symlink_to(outside)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.gitignore._O_NOFOLLOW", 0)
    try:
        with pytest.raises(PathResolutionError, match="symlinked \\.gitignore"):
            ensure_dobby_ignored(tmp_path)
    finally:
        monkeypatch.undo()


def test_gitignore_readonly_but_already_correct_is_not_an_error(tmp_path: Path) -> None:
    """Opening for write before checking need turned a no-op into a failed run.

    A read-only .gitignore that already lists the entry aborted build, validate
    and reverse_engineer with a raw PermissionError.
    """
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text(".dobby/\n", encoding="utf-8")
    gitignore.chmod(0o444)
    try:
        assert ensure_dobby_ignored(tmp_path) is False
    finally:
        gitignore.chmod(0o644)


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


def test_gitignore_rejects_non_utf8_with_a_named_cause(tmp_path: Path) -> None:
    """A raw UnicodeDecodeError escapes prepare() with no run directory."""
    (tmp_path / ".gitignore").write_bytes(b"\xff\xfe binary junk\n")

    with pytest.raises(PathResolutionError, match="not valid UTF-8"):
        ensure_dobby_ignored(tmp_path)


def _sparse_gitignore(path: Path, size: int) -> None:
    with path.open("wb") as handle:
        handle.write(b"target/\n")
        handle.truncate(size)


def test_gitignore_over_the_cap_is_refused_unread_and_left_unchanged(tmp_path: Path) -> None:
    """Either provider's worker can write .gitignore, and a sparse file of any
    apparent size costs nothing to plant: reading one whole exhausted memory."""
    gitignore = tmp_path / ".gitignore"
    _sparse_gitignore(gitignore, GITIGNORE_MAX_BYTES + 1)

    with pytest.raises(PathResolutionError, match=r"\.gitignore is larger than 4 MiB; Dobby did not read it"):
        ensure_dobby_ignored(tmp_path)

    assert gitignore.stat().st_size == GITIGNORE_MAX_BYTES + 1


def test_gitignore_at_the_cap_is_still_read(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    _sparse_gitignore(gitignore, GITIGNORE_MAX_BYTES)

    assert ensure_dobby_ignored(tmp_path) is True

    with gitignore.open("rb") as handle:
        handle.seek(GITIGNORE_MAX_BYTES)
        assert handle.read() == b"\n.dobby/\n"


def test_gitignore_that_grows_after_its_size_was_checked_is_read_only_up_to_that_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read itself is bounded, not only the size check before it: a file
    that grows in between is never read past the size that passed the check."""
    gitignore = tmp_path / ".gitignore"
    grown = 64 * 1024 * 1024
    _sparse_gitignore(gitignore, grown)
    real_fstat = os.fstat

    def reports_it_small(fileno):  # type: ignore[no-untyped-def]
        result = list(real_fstat(fileno))
        result[6] = len(b"target/\n")  # st_size, as it was a moment earlier
        return os.stat_result(result)

    monkeypatch.setattr("dobby_subagent_mcp.gitignore.os.fstat", reports_it_small)
    tracemalloc.start()
    try:
        assert ensure_dobby_ignored(tmp_path) is True
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1024 * 1024
    assert gitignore.stat().st_size == grown + len(b".dobby/\n")


def test_read_only_gitignore_fifo_is_refused_without_waiting_for_a_writer(tmp_path: Path) -> None:
    """Opening it for writing is denied, so the fallback reads it; a FIFO read
    would wait forever, on the event loop."""
    gitignore = tmp_path / ".gitignore"
    os.mkfifo(gitignore, 0o444)

    outcome = call_unless_blocked(lambda: ensure_dobby_ignored(tmp_path), gitignore)

    assert isinstance(outcome, PathResolutionError)
    assert "is not writable" in str(outcome)


def test_a_writable_gitignore_fifo_is_refused_as_not_a_regular_file(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    os.mkfifo(gitignore, 0o644)

    outcome = call_unless_blocked(lambda: ensure_dobby_ignored(tmp_path), gitignore)

    assert isinstance(outcome, PathResolutionError)
    assert str(outcome) == f".gitignore is not a regular file: {gitignore}"


def test_read_only_gitignore_over_the_cap_is_not_read_for_the_entry(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    with gitignore.open("wb") as handle:
        handle.write(b".dobby/\n")
        handle.truncate(GITIGNORE_MAX_BYTES + 1)
    gitignore.chmod(0o444)
    try:
        with pytest.raises(PathResolutionError, match="not writable"):
            ensure_dobby_ignored(tmp_path)
    finally:
        gitignore.chmod(0o644)


def test_gitignore_ending_in_a_bare_carriage_return_gets_a_newline_first(tmp_path: Path) -> None:
    """Only "\\n" ends a line for git, so the entry must not join the last line."""
    gitignore = tmp_path / ".gitignore"
    gitignore.write_bytes(b"target/\r")

    assert ensure_dobby_ignored(tmp_path) is True

    assert gitignore.read_bytes() == b"target/\r\n.dobby/\n"


def test_gitignore_with_crlf_endings_already_lists_the_entry(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    gitignore.write_bytes(b"target/\r\n.dobby/\r\n")

    assert ensure_dobby_ignored(tmp_path) is False

    assert gitignore.read_bytes() == b"target/\r\n.dobby/\r\n"
