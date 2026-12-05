"""Start Dobby's stdio server for the stop tests, with its runtime base inside the test's temp tree.

Mirrors conftest's in-process containment for a server subprocess: the
private runtime base is ``DOBBY_TEST_RUNTIME_BASE`` (never the user's cache
directory), and that base is exempt from the system-temp refusal because on
Linux pytest's own temp tree lives under /tmp. Everything else is the real
``main``. ``DOBBY_TEST_STARTUP_CATALOG_TIMEOUT`` shortens how long startup
waits for the model catalogs.
"""

from __future__ import annotations

import os
from pathlib import Path

from dobby_subagent_mcp import paths, server

_BASE = Path(os.environ["DOBBY_TEST_RUNTIME_BASE"]).resolve()
_real_is_inside_temp = paths.is_inside_temp


def _runtime_base(user_home: Path | None = None) -> Path:
    return _BASE


def _is_inside_temp(path: Path) -> bool:
    resolved = path.resolve()
    if resolved == _BASE or _BASE in resolved.parents:
        return False
    return _real_is_inside_temp(path)


paths.private_runtime_base = _runtime_base
paths.is_inside_temp = _is_inside_temp
if "DOBBY_TEST_STARTUP_CATALOG_TIMEOUT" in os.environ:
    server.STARTUP_CATALOG_TIMEOUT_SECONDS = float(os.environ["DOBBY_TEST_STARTUP_CATALOG_TIMEOUT"])
server.main()
