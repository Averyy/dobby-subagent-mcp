"""Stopping the server: one idempotent path for SIGTERM, SIGINT, SIGHUP and stdin EOF.

``serve_stdio`` owns the event loop, so the stop signals reach Dobby instead
of killing it outright (SIGTERM, SIGHUP) or cancelling only the main task and
then hanging on the SDK's stdin reader thread (SIGINT). Shutdown then:

1. cancels every run task. Each run's own cancel path asks its worker's
   process group to exit, so the worker stops its own commands, which Dobby
   cannot always find;
2. waits for those paths, without cancelling them further, at most
   ``TASK_WAIT_SECONDS``;
3. finishes whatever a run did not: its worker group killed, a final
   ``stop_reason: cancelled`` result naming the reason, and its private
   runtime removed;
4. kills catalog CLIs still running in their uncancellable threads, flushes,
   and leaves through ``os._exit``, so the stdin reader thread is never joined.

Meanwhile a watchdog thread SIGKILLs what is left of every worker group after
``WORKER_GRACE_SECONDS`` (only groups Dobby started in their own session, and
never one already killed or seen empty). Claude Code kills an MCP server half
a second after it first asks it to stop, no worker may outlive its own, and
one run's clean-up can hold the event loop for longer than that. The thread
also does the whole cleanup synchronously and exits if the asynchronous path
has not finished after ``WATCHDOG_SECONDS``. Requesting a shutdown again is a
no-op, so a repeated signal is harmless.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING

from dobby_subagent_mcp.catalog import kill_catalog_probes
from dobby_subagent_mcp.logging_utils import get_logger

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from dobby_subagent_mcp.background_runs import BackgroundRunManager
    from dobby_subagent_mcp.runner import ActiveRun, DobbyRunner


WORKER_GRACE_SECONDS = 0.3
TASK_WAIT_SECONDS = 1.5
WATCHDOG_SECONDS = 3.0
# How long the watchdog waits for the loop thread to let go of a run it is
# finalizing before it exits regardless.
_WATCHDOG_LOCK_SECONDS = 0.5
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
STDIN_CLOSED_REASON = "Dobby server stopped (stdin closed)"


def signal_reason(sig: int) -> str:
    return f"Dobby server stopped ({signal.Signals(sig).name})"


class ShutdownCoordinator:
    def __init__(
        self,
        runner: DobbyRunner,
        background_runs: BackgroundRunManager,
        *,
        exit_process: Callable[[int], object] = os._exit,
        task_wait_seconds: float = TASK_WAIT_SECONDS,
        watchdog_seconds: float = WATCHDOG_SECONDS,
        kill_probes: Callable[[], None] = kill_catalog_probes,
        logger: logging.Logger | None = None,
    ) -> None:
        self._runner = runner
        self._background_runs = background_runs
        self._exit_process = exit_process
        self._task_wait_seconds = task_wait_seconds
        self._watchdog_seconds = watchdog_seconds
        self._kill_probes = kill_probes
        self._logger = logger or get_logger("shutdown")
        self._state_lock = threading.Lock()
        self._runs: list[ActiveRun] = []
        self._task: asyncio.Task | None = None
        self._exit_claimed = False
        self.reason: str | None = None
        self.exit_code = 0
        self.stop_requested = asyncio.Event()
        # Set once cleanup is done, just before exiting; stops the watchdog.
        self.finished = threading.Event()

    def request(self, reason: str, exit_code: int = 0) -> None:
        """Begin shutting down; only the first request counts. Call from the event loop."""
        with self._state_lock:
            if self.reason is not None:
                return
            self.reason, self.exit_code = reason, exit_code
        threading.Thread(target=self._watchdog, name="dobby-shutdown-watchdog", daemon=True).start()
        runs = {run.task_id: run for run in self._runner.active_runs()}
        for run in self._background_runs.pending_runs():
            # A background run whose task has not started is not registered yet.
            runs.setdefault(run.task_id, run)
        self._runs = list(runs.values())
        self._logger.warning("Shutting down: %s; stopping %d run(s)", reason, len(self._runs))
        self._runner.mark_stopped(self._runs, reason)
        self._task = asyncio.get_running_loop().create_task(self._shutdown(), name="dobby-shutdown")
        self.stop_requested.set()

    async def wait(self) -> None:
        """Wait until the shutdown requested earlier has finished (in production it never returns)."""
        await self.stop_requested.wait()
        assert self._task is not None
        await asyncio.shield(self._task)

    async def _shutdown(self) -> None:
        try:
            current = asyncio.current_task()
            tasks = {run.task for run in self._runs if run.task is not None and run.task is not current}
            for task in tasks:
                task.cancel()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._task_wait_seconds
            pending = {task for task in tasks if not task.done()}
            while pending and loop.time() < deadline:
                try:
                    # asyncio.wait never cancels what it waits on.
                    _done, pending = await asyncio.wait(pending, timeout=deadline - loop.time())
                except asyncio.CancelledError:
                    # Shielded: a cancel of the shutdown itself never cuts the cleanup short.
                    continue
            self._finalize(lock_timeout=-1)
        finally:
            self._exit(flush=(sys.stdout, sys.stderr))

    def _finalize(self, *, lock_timeout: float) -> None:
        reason = self.reason or ""
        for run in self._runs:
            try:
                self._runner.finalize_stopped_run(run, reason, lock_timeout=lock_timeout)
            except Exception:
                self._logger.exception("Could not finish cleaning up run %s", run.task_id)
        with suppress(Exception):
            self._kill_probes()

    def _watchdog(self) -> None:
        grace = min(WORKER_GRACE_SECONDS, self._watchdog_seconds)
        if self.finished.wait(grace):
            return
        self._runner.kill_worker_groups(self._runs)
        if self.finished.wait(self._watchdog_seconds - grace):
            return
        self._logger.error(
            "Shutdown did not finish within %.1fs; cleaning up from the watchdog", self._watchdog_seconds
        )
        self._runner.kill_worker_groups(self._runs)
        self._finalize(lock_timeout=_WATCHDOG_LOCK_SECONDS)
        # Flushes nothing: a client that stopped reading must not block the exit.
        self._exit(flush=())

    def _exit(self, *, flush: tuple) -> None:
        for stream in flush:
            with suppress(Exception):
                stream.flush()
        self.finished.set()
        with self._state_lock:
            if self._exit_claimed:
                return
            self._exit_claimed = True
        self._exit_process(self.exit_code)


def install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    coordinator: ShutdownCoordinator,
    signals: tuple[int, ...] = STOP_SIGNALS,
) -> None:
    for sig in signals:
        loop.add_signal_handler(sig, coordinator.request, signal_reason(sig), 128 + sig)


async def serve(server: MCPServer, coordinator: ShutdownCoordinator) -> None:
    """Serve stdio until stdin closes or a stop is requested, then shut down exactly once."""
    serving = asyncio.ensure_future(server.run_stdio_async())
    stopping = asyncio.ensure_future(coordinator.stop_requested.wait())
    try:
        await asyncio.wait({serving, stopping}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopping.cancel()
    if serving.done():
        failure = None if serving.cancelled() else serving.exception()
        if failure is None:
            coordinator.request(STDIN_CLOSED_REASON, 0)
        else:
            get_logger("shutdown").error("The stdio transport failed", exc_info=failure)
            coordinator.request(f"Dobby server stopped (the stdio transport failed: {failure!r})", 1)
    await coordinator.wait()
    # Only reached when exiting did not end the process (tests): stop reading.
    serving.cancel()
    with suppress(asyncio.CancelledError, Exception):
        await serving


def serve_stdio(server: MCPServer, runner: DobbyRunner, background_runs: BackgroundRunManager) -> None:
    """Run the stdio server on a loop Dobby owns, with its stop signals handled. Exits the process."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        coordinator = ShutdownCoordinator(runner, background_runs)
        install_signal_handlers(loop, coordinator)
        loop.run_until_complete(serve(server, coordinator))
    finally:
        asyncio.set_event_loop(None)
        loop.close()
