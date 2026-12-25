"""Show the log lines for one call id or one session id.

Usage (from the project root):
    python scripts/trace_logs.py 86300ebe          # one chat question or page run
    python scripts/trace_logs.py 5b1e07aa          # everything in one browser session
    (the MCP server's own log, mcp_server.log, is merged in by time when it exists)
    python scripts/trace_logs.py 86300ebe --log-file path/to/finsight.log

The call id of an answer is on ``QAResponse.call_id``; the session id is shown
at the bottom of the sidebar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.config import get_settings  # noqa: E402
from src.utils.log_trace import trace_many  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("id", help="a call id or a session id")
    parser.add_argument("--log-file", type=Path, help="default: <data_dir>/logs/finsight.log")
    args = parser.parse_args()

    log_dir = get_settings().storage.data_dir / "logs"
    # The app's log and, if the market tools ran through MCP, the server's log, merged by time.
    log_files = [args.log_file] if args.log_file else [
        log_dir / "finsight.log", log_dir / "mcp_server.log"
    ]
    log_file = log_files[0]
    found = 0
    for line in trace_many(args.id, log_files):
        print(line)
        found += 1
    if not found:
        print(f"No log lines found for {args.id!r} in {log_file} (and its rotated files).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
