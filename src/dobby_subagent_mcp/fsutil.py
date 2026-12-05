"""Small file-system helpers shared by every worker backend."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import os
from pathlib import Path
import stat


_MIB = 1024 * 1024
# Never follow a final symlink, never wait on a FIFO's writer, never leak the
# descriptor into a worker started while the file is open.
_SAFE_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
# A configuration file Dobby parses: a Codex config.toml, agy's MCP config or
# settings. Real ones are a few KB. The cap keeps a planted or runaway file
# from exhausting memory or holding the event loop in the parser.
CONFIG_MAX_BYTES = _MIB


def write_private_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` with owner-only (0600) permissions.

    Private runtime files (a mirrored ``config.toml``, an ``agy`` MCP config or
    settings file, a review lens definition) can embed MCP server env blocks
    holding API keys or the caller's task. A plain ``write_text`` creates them
    0644 under the default umask, leaving them readable by other local users;
    force 0600 at creation.
    """
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(text)


@dataclass(frozen=True)
class FileRead:
    """What ``read_regular_file`` found.

    ``data`` is None when nothing was read: the file is missing (``issue`` is
    None) or could not be read safely (``issue`` says why). A file over the
    size cap sets ``too_large``; ``data`` then holds its tail when one was
    asked for, and None otherwise.
    """

    data: bytes | None
    issue: str | None = None
    too_large: bool = False


def read_regular_file(
    path: Path | str,
    *,
    max_bytes: int,
    keep_tail: bool = False,
    dir_fd: int | None = None,
    label: str | None = None,
    follow_symlinks: bool = False,
) -> FileRead:
    """Read a file a worker may have tampered with, without blocking or following it.

    Only a regular file is read: a symlink is never followed, and a FIFO,
    socket or device is reported unreadable without being waited on, so a
    worker cannot make the read block, copy in another file, or stream
    ``/dev/zero``. At most ``max_bytes`` are read. A larger file is unreadable,
    or with ``keep_tail`` yields its last ``max_bytes`` from the first line
    that starts inside them. ``path`` is relative to ``dir_fd`` when one is
    given; ``label`` names the file in ``issue``.

    ``follow_symlinks`` is only for a file no worker can write, such as the
    user's own configuration, which a dotfiles setup links. What the link
    reaches must still be a regular file within ``max_bytes``.
    """
    name = label if label is not None else str(path)
    flags = _SAFE_READ_FLAGS & ~os.O_NOFOLLOW if follow_symlinks else _SAFE_READ_FLAGS
    try:
        fd = os.open(path, flags, dir_fd=dir_fd)
    except (FileNotFoundError, NotADirectoryError):
        # As ``Path.exists`` reports, a path through a file is missing.
        return FileRead(None)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return FileRead(None, f"{name} is a symbolic link; Dobby did not follow it.")
        return FileRead(None, f"{name} could not be opened: {exc.strerror or exc}")
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            return FileRead(None, f"{name} is not a regular file; Dobby did not read it.")
        size = metadata.st_size
        if size <= max_bytes:
            return FileRead(_read_span(fd, 0, size))
        limit = _size_label(max_bytes)
        if not keep_tail:
            return FileRead(None, f"{name} is larger than {limit}; Dobby did not read it.", too_large=True)
        tail = _read_span(fd, size - max_bytes, max_bytes)
        # The span starts mid-line; drop that fragment.
        tail = tail[tail.find(b"\n") + 1 :] if b"\n" in tail else b""
        return FileRead(tail, f"{name} is larger than {limit}; Dobby read only its end.", too_large=True)
    except OSError as exc:
        return FileRead(None, f"{name} could not be read: {exc.strerror or exc}")
    finally:
        os.close(fd)


def _read_span(fd: int, offset: int, count: int) -> bytes:
    """Up to ``count`` bytes from ``offset``; fewer if the file shrank meanwhile."""
    with open(fd, "rb", closefd=False) as handle:
        handle.seek(offset)
        return handle.read(count)


def _size_label(count: int) -> str:
    return f"{count // _MIB} MiB" if count % _MIB == 0 else f"{count} bytes"
