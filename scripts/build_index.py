"""Build the knowledge-base vector index, then optionally run a test query.

Usage (from the project root, with keys in .env):
    python scripts/build_index.py
    python scripts/build_index.py --query "What is an ETF?" --category investing_basics
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.retriever import Retriever  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--query", help="Run a test search after indexing.")
    parser.add_argument("--category", help="Limit the test search to one category.")
    args = parser.parse_args()

    setup_logging("INFO")
    retriever = Retriever()
    count = retriever.build_index()
    print(f"Indexed {count} chunks into {retriever.store.name}.")

    if args.query:
        result = retriever.retrieve(args.query, args.category)
        if not result:
            print("No passages above the minimum score.")
            return 0
        for hit in result.hits:
            print(f"{hit.score:.3f}  {hit.chunk.title}  [{hit.chunk.id}]")
        print("\nSources:")
        for number in range(1, len(result.hits) + 1):
            source = result.source(number)
            print(f"- {source.title}: {source.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
