from __future__ import annotations

import argparse
import json
from pathlib import Path

from dobby_subagent_mcp.repo_state import _build_repo_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture a repo snapshot for Dobby Subagent.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--include-head", action="store_true")
    parser.add_argument("--use-metadata-fingerprints", action="store_true")
    # Repeated: each writable root whose protected paths are fingerprinted
    # along with the repository's.
    parser.add_argument("--protected-root", action="append", default=[], dest="protected_roots")
    # Repeated: each other directory the worker can write (Codex's /tmp),
    # where only git's code paths are fingerprinted.
    parser.add_argument("--temp-root", action="append", default=[], dest="temp_roots")
    args = parser.parse_args()

    snapshot = _build_repo_snapshot(
        Path(args.repo_root),
        include_head=args.include_head,
        use_metadata_fingerprints=args.use_metadata_fingerprints,
        protected_roots=[Path(root) for root in args.protected_roots],
        temp_roots=[Path(root) for root in args.temp_roots],
    )
    print(json.dumps(snapshot.model_dump(mode="json")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
