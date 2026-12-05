"""The review-scope helper: lists a review's change and reads its bounded diff, then prints it as JSON.

Started by ``review_scope.capture_review_scope_with_deadline`` with ``python
-I`` from ``/``, in its own session, so neither a module in the repository nor
a git command it runs can outlive the run's deadline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.review_scope import collect_review_scope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List a Dobby review's change and read its bounded diff.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--merge-base", required=True)
    # Repeated, always as --path=<path>: a path starting with `-` stays a value.
    parser.add_argument("--path", action="append", default=[], dest="paths")
    args = parser.parse_args(argv)
    try:
        collected = collect_review_scope(Path(args.repo_root), args.merge_base, args.paths)
    except RunnerError as exc:
        print(" ".join(str(exc).split()), file=sys.stderr)
        return 2
    print(collected.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
