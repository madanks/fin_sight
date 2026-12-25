"""Find the log lines of one call or one session, across rotated log files."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

_SEPARATOR = " | "


def _log_files(log_file: Path) -> list[Path]:
    """The log and its rotated copies, oldest first (finsight.log.3 ... finsight.log)."""
    rotated = sorted(
        (p for p in log_file.parent.glob(f"{log_file.name}.*") if p.suffix[1:].isdigit()),
        key=lambda p: int(p.suffix[1:]),
        reverse=True,
    )
    return [*rotated, log_file] if log_file.exists() else rotated


def trace(trace_id: str, log_file: Path) -> Iterator[str]:
    """Yield every line whose session id or call id equals ``trace_id``.

    Lines that do not start a new record (the rest of a traceback) are kept
    with the record before them.
    """
    keep = False
    for path in _log_files(log_file):
        with path.open(encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                line = raw.rstrip("\n")
                parts = line.split(_SEPARATOR, 5)
                if len(parts) == 6:  # a new record: time | level | session | call | logger | msg
                    keep = trace_id in (parts[2], parts[3])
                if keep:
                    yield line


def trace_many(trace_id: str, log_files: list[Path]) -> Iterator[str]:
    """Like ``trace`` over several logs (the app's and the MCP server's), in time order.

    Each record keeps its continuation lines; records are ordered by their timestamp text,
    which sorts correctly because it is year-first. Ties keep file order.
    """
    records: list[tuple[str, int, list[str]]] = []
    order = 0
    for log_file in log_files:
        for line in trace(trace_id, log_file):
            if len(line.split(_SEPARATOR, 5)) == 6 or not records or records[-1][1] != order:
                order += 1
                records.append((line[:23], order, [line]))
            else:
                records[-1][2].append(line)
        order += 1
    for _, _, lines in sorted(records, key=lambda r: r[0]):
        yield from lines
