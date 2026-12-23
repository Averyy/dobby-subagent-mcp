"""Stopping what a run's worker left running outside its process group.

Killing a worker's group misses a process that moved to a group or session of
its own, as every command Codex starts does: one left in the background (an
emulator, a development server) would run until the next reboot. Its parent is
gone by then, so the process tree does not say whose it is. Its environment
does: every worker gets ``DOBBY_RUN_ID=<task id>`` and a ``TMPDIR`` inside the
run's private runtime, and its children inherit both.

A process is the run's when its environment holds either, and so is everything
in its process group or below it: only the worker's own descendants can join a
group in a session they created. That covers macOS's own programs (``zsh``,
``sleep``), whose environment macOS hides, when they run beside a process it
does not hide. One made of nothing else is not found there. A command line
proves nothing: anyone may be reading the run's log.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

from dobby_subagent_mcp.models import RUN_ID_ENV


# How long the leftovers of a run that ended by itself get to exit before SIGKILL.
LEFTOVER_GRACE_SECONDS = 1.0
_POLL_SECONDS = 0.05
_PS_TIMEOUT_SECONDS = 5.0
_NAMED_IN_WARNING = 5


class _Process(NamedTuple):
    pid: int
    parent: int
    group: int
    command: str


def stop_leftovers(
    private_root: Path, *, killed_group: int | None = None, grace: float = LEFTOVER_GRACE_SECONDS
) -> str | None:
    """Stop every process of the run whose private runtime is ``private_root``; a warning, or None when there was none.

    Call it once the worker's own group, ``killed_group``, has had its
    SIGKILL: its members can still be listed for a moment, and are no
    leftovers. The startup sweep calls it before it kills a dead server's
    group, so there it finds the worker too. SIGTERM first and SIGKILL after
    ``grace``; with no grace SIGKILL at once, as for a cancelled run.
    Synchronous: one look at the process table when nothing was left.
    """
    table = _processes()
    if table is None:
        return "Dobby could not list processes, so it did not check whether the worker left any running."
    found = _of_run(table, private_root, killed_group)
    if not found:
        return None
    stopped = dict(found)
    if grace > 0:
        _signal(found, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while found and time.monotonic() < deadline:
            time.sleep(_POLL_SECONDS)
            found = _still_running(stopped, private_root, killed_group)
            stopped.update(found)
    _signal(found, signal.SIGKILL)
    names = [f"{_name(process.command)} (pid {pid})" for pid, process in sorted(stopped.items())]
    if len(names) > _NAMED_IN_WARNING:
        names[_NAMED_IN_WARNING:] = [f"{len(names) - _NAMED_IN_WARNING} more"]
    return f"Dobby stopped what the worker left running after it ended: {', '.join(names)}."


def _of_run(table: dict[int, _Process], private_root: Path, killed_group: int | None) -> dict[int, _Process]:
    """The run's processes: those marked by their environment, their groups, and everything below them."""
    markers = (f" {RUN_ID_ENV}={private_root.name} ", f" TMPDIR={private_root}{os.sep}")
    environments = _environments(table)
    marked = {pid for pid, environment in environments.items() if any(marker in environment for marker in markers)}
    if not marked:
        return {}
    groups = {table[pid].group for pid in marked} - {os.getpgrp()}
    members = marked | {pid for pid, process in table.items() if process.group in groups}
    while below := {pid for pid, process in table.items() if process.parent in members} - members:
        members |= below
    return {
        pid: table[pid] for pid in members if pid > 1 and pid != os.getpid() and table[pid].group != killed_group
    }


def _still_running(
    known: dict[int, _Process], private_root: Path, killed_group: int | None
) -> dict[int, _Process]:
    """``known`` processes that are still there, and any the run has started since."""
    table = _processes()
    if table is None:
        return {}
    same = {pid: table[pid] for pid, process in known.items() if pid in table and table[pid].command == process.command}
    return {**_of_run(table, private_root, killed_group), **same}


def _signal(processes: dict[int, _Process], sig: signal.Signals) -> None:
    for pid in processes:
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)


def _name(command: str) -> str:
    """The program alone: its arguments can hold anything, a password included."""
    return os.path.basename(command.split(None, 1)[0]) if command.strip() else "unknown"


def _processes() -> dict[int, _Process] | None:
    """Every process that has not exited; None when ``ps`` fails. Linux needs no ``ps``, which containers often lack."""
    if sys.platform != "darwin":
        return dict(_proc_processes())
    rows = _ps("pid=,ppid=,pgid=,stat=,command=")
    if rows is None:
        return None
    table: dict[int, _Process] = {}
    for row in rows:
        fields = row.split(None, 4)
        with suppress(ValueError, IndexError):
            pid, parent, group = (int(field) for field in fields[:3])
            if not fields[3].startswith("Z"):
                table[pid] = _Process(pid, parent, group, fields[4] if len(fields) == 5 else "")
    return table


def _proc_processes() -> Iterator[tuple[int, _Process]]:
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        # One that exits meanwhile is skipped.
        with suppress(OSError, ValueError, IndexError):
            # ``pid (name) state ppid pgrp ...``, where the name can hold spaces and parentheses.
            state, parent, group = _proc_text(entry, "stat").rpartition(")")[2].split()[:3]
            if state != "Z":
                yield int(entry), _Process(int(entry), int(parent), int(group), _proc_text(entry, "cmdline").strip())


def _proc_text(pid: int | str, name: str) -> str:
    return Path(f"/proc/{pid}/{name}").read_bytes().decode("utf-8", "replace").replace("\0", " ")


def _environments(table: dict[int, _Process]) -> dict[int, str]:
    """Each process's environment as `` KEY=value KEY=value ``, where the system shows it to us."""
    environments: dict[int, str] = {}
    if sys.platform != "darwin":
        for pid in table:
            # Another user's, or already gone.
            with suppress(OSError):
                environments[pid] = f" {_proc_text(pid, 'environ')} "
        return environments
    for row in _ps("pid=,command=", environment=True) or []:
        fields = row.split(None, 1)
        with suppress(ValueError, IndexError):
            pid, text = int(fields[0]), fields[1]
            # ps appends the environment to the command line, which proves nothing itself.
            if pid in table and text.startswith(table[pid].command):
                environments[pid] = f" {text[len(table[pid].command) :].strip()} "
    return environments


def _ps(columns: str, *, environment: bool = False) -> list[str] | None:
    try:
        listing = subprocess.run(
            ["ps", *(["-E"] if environment else []), "-ww", "-A", "-o", columns],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=_PS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return listing.stdout.splitlines() if listing.returncode == 0 else None
