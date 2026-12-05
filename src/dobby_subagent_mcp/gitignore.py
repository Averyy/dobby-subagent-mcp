from __future__ import annotations

import errno
import os
from pathlib import Path
import stat

from dobby_subagent_mcp.fsutil import read_regular_file
from dobby_subagent_mcp.models import DOBBY_GITIGNORE_ENTRY
from dobby_subagent_mcp.paths import PathResolutionError


# Present on macOS and Linux, the platforms Dobby supports. Kept as a lookup
# with a pre-check fallback so a platform without it degrades to a racy check
# rather than an AttributeError that would break every mutating run.
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# Far above any real .gitignore. Either provider's worker can write the file,
# and it is read on the event loop, so a larger one is refused unread: a
# sparse file of any apparent size costs nothing to plant and would otherwise
# be read whole into memory.
GITIGNORE_MAX_BYTES = 4 * 1024 * 1024


def _entry_present(text: str) -> bool:
    # rstrip, not strip: leading whitespace is significant in a gitignore
    # pattern, so " .dobby/" does not ignore the directory and must not
    # be mistaken for an entry that does.
    return any(
        line.rstrip()
        in {DOBBY_GITIGNORE_ENTRY, DOBBY_GITIGNORE_ENTRY.rstrip("/")}
        for line in text.split("\n")
    )


def _already_ignored(gitignore_path: Path) -> bool:
    """Whether the entry is present, reading only. Used when writing is denied.

    Read as a regular file within the cap, never through a link: a FIFO here
    cannot be opened for writing without permission, and would otherwise
    block this read forever.
    """
    read = read_regular_file(gitignore_path, max_bytes=GITIGNORE_MAX_BYTES)
    if read.data is None:
        return False
    try:
        return _entry_present(read.data.decode("utf-8"))
    except UnicodeDecodeError:
        return False


def ensure_dobby_ignored(repo_root: Path) -> bool:
    """Append Dobby's ignore entry, refusing symlinked or multiply-linked files.

    The refusals are enforced against an open descriptor rather than the path.
    Checking ``is_symlink``/``st_nlink`` on the pathname and then reopening that
    pathname to append leaves a window in which the file can be replaced, so the
    append could follow a symlink or write through a second hard link — exactly
    what these guards exist to prevent.
    """
    gitignore_path = repo_root / ".gitignore"

    if _O_NOFOLLOW == 0 and gitignore_path.is_symlink():
        # Best effort where the open flag does not exist. Racy by nature, which
        # is why it is only the fallback.
        raise PathResolutionError(
            f"Refusing to update symlinked .gitignore: {gitignore_path}"
        )

    try:
        # O_APPEND so every write lands atomically at end of file: a plain seek
        # to EOF can be overtaken by another process appending, and this file is
        # shared with the user's own tooling.
        descriptor = os.open(
            gitignore_path,
            os.O_RDWR | os.O_APPEND | os.O_CREAT | _O_NOFOLLOW,
            0o644,
        )
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.EMLINK}:
            raise PathResolutionError(
                f"Refusing to update symlinked .gitignore: {gitignore_path}"
            ) from exc
        if exc.errno == errno.EISDIR:
            raise PathResolutionError(
                f".gitignore is not a regular file: {gitignore_path}"
            ) from exc
        if exc.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
            # Opening for write before checking whether anything needs writing
            # would fail a run whose .gitignore is read-only but already
            # correct. Fall back to a read to answer that.
            if _already_ignored(gitignore_path):
                return False
            raise PathResolutionError(
                f"Cannot update .gitignore to ignore {DOBBY_GITIGNORE_ENTRY}: "
                f"{gitignore_path} is not writable"
            ) from exc
        raise

    # Checked on the descriptor before it is wrapped: a FIFO cannot be
    # opened as a read-write buffered file at all.
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):
        os.close(descriptor)
        raise PathResolutionError(
            f".gitignore is not a regular file: {gitignore_path}"
        )
    with os.fdopen(descriptor, "rb+") as handle:
        if info.st_nlink > 1:
            raise PathResolutionError(
                f"Refusing to update multiply-linked .gitignore: {gitignore_path}"
            )
        if info.st_size > GITIGNORE_MAX_BYTES:
            raise PathResolutionError(
                f".gitignore is larger than {GITIGNORE_MAX_BYTES // (1024 * 1024)} MiB; "
                f"Dobby did not read it: {gitignore_path}"
            )
        # Only the size just checked, even if the file has grown since.
        raw = handle.read(info.st_size)

        try:
            existing = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            # A raw ValueError here escapes prepare() as an opaque failure with
            # no run directory; name the cause instead.
            raise PathResolutionError(
                f".gitignore is not valid UTF-8: {gitignore_path}"
            ) from exc
        if _entry_present(existing):
            return False

        # Decided from the raw text, not splitlines(): a file ending in exactly
        # one newline already terminates its last entry, and treating it as
        # unterminated inserted a stray blank line before ours. Only "\n"
        # ends a line for git, so a file ending in a bare "\r" is unterminated.
        if existing and not existing.endswith("\n"):
            handle.write(b"\n")
        handle.write(f"{DOBBY_GITIGNORE_ENTRY}\n".encode("utf-8"))

    return True
