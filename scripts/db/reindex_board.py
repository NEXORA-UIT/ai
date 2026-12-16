"""Reindex exactly one board from exported original source files."""

import argparse
import sys
from pathlib import Path
from uuid import UUID

from scripts.local_env import load_local_env
from src.embedding.runtime import close_default_embedder
from src.ingestion.reindex import reindex_board


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-id", required=True, type=UUID)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Validate without writes or Gemini calls"
    )
    args = parser.parse_args(argv)
    load_local_env(Path(__file__).resolve().parents[2] / ".env")
    try:
        result = reindex_board(args.board_id, args.sources, check_only=args.check)
        if result.failed_document_id:
            print(
                f"Reindex failed: board={result.board_id} succeeded={result.succeeded} "
                f"failed_document={result.failed_document_id}; board remains paused. "
                "Correct the source/provider problem and rerun the same board command.",
                file=sys.stderr,
            )
            return 1
        action = "Check passed" if args.check else "Reindex complete"
        print(
            f"{action}: board={result.board_id} documents={result.document_count} "
            f"succeeded={result.succeeded}"
        )
        return 0
    except Exception:
        print(
            "Reindex failed. Check the board, source manifest, database schema "
            "and Gemini configuration; "
            "an unfinished run remains paused until a successful rerun.",
            file=sys.stderr,
        )
        return 1
    finally:
        close_default_embedder()


if __name__ == "__main__":
    raise SystemExit(main())
