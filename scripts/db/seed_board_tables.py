"""Seed isolated test board and card tables for AI multi-tool validation.

Only manipulates tables and rows with the dedicated test Board UUID:
aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import psycopg

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.local_env import load_local_env  # noqa: E402
from src.persistence.config import (  # noqa: E402
    DATABASE_BOOTSTRAP_CONNECT_TIMEOUT_SECONDS,
)

TEST_BOARD_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
TEST_WORKSPACE_ID = "11111111-1111-1111-1111-111111111111"
TEST_USER_ID = "00000000-0000-0000-0000-000000000001"
ALLOW_TEST_SEED_ENV = "ALLOW_TEST_SEED"
CONFIRM_TEST_DB_ENV = "CONFIRM_TEST_DB"
CONFIRM_TEST_SCHEMA_ENV = "CONFIRM_TEST_SCHEMA"
FIXTURE_DESCRIPTION_SIGNATURE = "Dedicated test board for AI Multi-Tool Copilot"

DDL = """
CREATE TABLE IF NOT EXISTS "User" (
    "id" UUID PRIMARY KEY,
    "email" TEXT UNIQUE NOT NULL,
    "fullName" TEXT NOT NULL,
    "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS "Board" (
    "id" UUID PRIMARY KEY,
    "workspaceId" UUID NOT NULL,
    "name" TEXT NOT NULL,
    "description" TEXT,
    "archivedAt" TIMESTAMPTZ,
    "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS "List" (
    "id" UUID PRIMARY KEY,
    "boardId" UUID NOT NULL REFERENCES "Board"("id") ON DELETE CASCADE,
    "name" TEXT NOT NULL,
    "statusGroup" TEXT NOT NULL DEFAULT 'TODO',
    "position" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "archivedAt" TIMESTAMPTZ,
    "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS "Card" (
    "id" UUID PRIMARY KEY,
    "boardId" UUID NOT NULL REFERENCES "Board"("id") ON DELETE CASCADE,
    "listId" UUID NOT NULL REFERENCES "List"("id") ON DELETE CASCADE,
    "cardKey" TEXT NOT NULL DEFAULT 'CARD-1',
    "title" TEXT NOT NULL,
    "description" TEXT,
    "priority" TEXT NOT NULL DEFAULT 'MEDIUM',
    "dueDate" TIMESTAMPTZ,
    "position" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "archivedAt" TIMESTAMPTZ,
    "deletedAt" TIMESTAMPTZ,
    "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def seed_test_board(
    db_url: str,
    *,
    expected_db: str | None = None,
    expected_schema: str | None = None,
) -> None:
    allow_seed = os.environ.get(ALLOW_TEST_SEED_ENV, "").strip().lower()
    if allow_seed not in ("1", "true", "yes"):
        raise RuntimeError(
            f"Seeding aborted: {ALLOW_TEST_SEED_ENV}=1 is required to seed "
            "test board fixtures. Refusing to run DDL or cleanup against "
            "unconfirmed target database."
        )

    target_db = expected_db or os.environ.get(CONFIRM_TEST_DB_ENV, "").strip()
    if not target_db:
        raise RuntimeError(
            "Seeding aborted: Target test database confirmation is required. "
            f"Specify expected_db or set {CONFIRM_TEST_DB_ENV}=<dbname>."
        )

    parsed = urlparse(db_url)
    url_db = parsed.path.lstrip("/")
    if url_db != target_db:
        raise RuntimeError(
            f"Seeding aborted: Target database mismatch! "
            f"Expected '{target_db}', but URL connects to '{url_db}'."
        )

    target_schema = (
        expected_schema or os.environ.get(CONFIRM_TEST_SCHEMA_ENV, "").strip()
    )

    print(f"Connecting to database host={parsed.hostname}, db={url_db}...")

    with psycopg.connect(
        db_url,
        autocommit=True,
        connect_timeout=DATABASE_BOOTSTRAP_CONNECT_TIMEOUT_SECONDS,
    ) as conn:
        with conn.cursor() as cur:
            # 1. Verify connected target database and schema before DDL or cleanup
            cur.execute("SELECT current_database(), current_schema();")
            target_row = cur.fetchone()
            if target_row is None:
                raise RuntimeError("Failed to verify connected database target.")
            connected_db = (
                target_row[0]
                if isinstance(target_row, tuple)
                else target_row.get("current_database")
            )
            connected_schema = (
                target_row[1]
                if isinstance(target_row, tuple)
                else target_row.get("current_schema")
            )
            if connected_db != target_db:
                raise RuntimeError(
                    f"Seeding aborted: Connected database mismatch! "
                    f"Expected '{target_db}', but connected to '{connected_db}'."
                )
            if target_schema and connected_schema != target_schema:
                raise RuntimeError(
                    "Seeding aborted: Connected schema mismatch! "
                    f"Expected schema '{target_schema}', but "
                    f"connected to '{connected_schema}'."
                )

            # 2. Ensure tables exist
            cur.execute(DDL)

            # 3. Check fixture ownership of existing board before cleanup
            cur.execute(
                'SELECT "description" FROM "Board" WHERE "id" = %s::uuid;',
                (TEST_BOARD_ID,),
            )
            existing_row = cur.fetchone()
            if existing_row is not None:
                existing_desc = (
                    existing_row[0]
                    if isinstance(existing_row, tuple)
                    else existing_row.get("description")
                )
                if not existing_desc or FIXTURE_DESCRIPTION_SIGNATURE not in str(
                    existing_desc
                ):
                    raise RuntimeError(
                        f"Aborting cleanup: Board {TEST_BOARD_ID} exists but "
                        "does not match fixture signature "
                        f"'{FIXTURE_DESCRIPTION_SIGNATURE}'. Refusing to delete."
                    )

            # 3. Cleanup fixture records for test board
            cur.execute(
                'DELETE FROM "Card" WHERE "boardId" = %s::uuid;',
                (TEST_BOARD_ID,),
            )
            cur.execute(
                'DELETE FROM "List" WHERE "boardId" = %s::uuid;',
                (TEST_BOARD_ID,),
            )
            cur.execute(
                'DELETE FROM "Board" WHERE "id" = %s::uuid;',
                (TEST_BOARD_ID,),
            )

            # 3. Seed User
            cur.execute(
                """
                INSERT INTO "User" ("id", "email", "fullName")
                VALUES (%s::uuid, %s, %s)
                ON CONFLICT ("id") DO UPDATE SET "fullName" = EXCLUDED."fullName";
                """,
                (TEST_USER_ID, "tester@nexora.uit.edu.vn", "AI Test Runner"),
            )

            # 4. Seed Board
            cur.execute(
                """
                INSERT INTO "Board" ("id", "workspaceId", "name", "description")
                VALUES (%s::uuid, %s::uuid, %s, %s);
                """,
                (
                    TEST_BOARD_ID,
                    TEST_WORKSPACE_ID,
                    "Sprint 3 - Core Features",
                    "Dedicated test board for AI Multi-Tool Copilot",
                ),
            )

            # 5. Seed Lists (TODO, IN_PROGRESS, DONE)
            list_todo = "11111111-0000-0000-0000-000000000001"
            list_in_progress = "11111111-0000-0000-0000-000000000002"
            list_done = "11111111-0000-0000-0000-000000000003"

            cur.execute(
                """
                INSERT INTO "List" ("id", "boardId", "name", "statusGroup", "position")
                VALUES 
                    (%s::uuid, %s::uuid, 'Backlog', 'TODO', 1.0),
                    (%s::uuid, %s::uuid, 'Developing', 'IN_PROGRESS', 2.0),
                    (%s::uuid, %s::uuid, 'Finished', 'DONE', 3.0);
                """,
                (
                    list_todo,
                    TEST_BOARD_ID,
                    list_in_progress,
                    TEST_BOARD_ID,
                    list_done,
                    TEST_BOARD_ID,
                ),
            )

            # 6. Seed Cards
            # Card 1: IN_PROGRESS, future due date (Active, not overdue)
            # Card 2: IN_PROGRESS, past due date (Overdue!)
            # Card 3: DONE, past due date (Finished, so NOT overdue!)
            # Card 4: TODO, future due date (Active, not overdue)
            # Card 5: TODO, archivedAt = NOW() (Archived, must be excluded!)
            cur.execute(
                """
                INSERT INTO "Card" (
                    "id", "boardId", "listId", "cardKey", "title",
                    "description", "priority", "dueDate", "position",
                    "archivedAt", "deletedAt"
                )
                VALUES 
                    (
                        'c0000000-0000-0000-0000-000000000001'::uuid,
                        %s::uuid, %s::uuid, 'CARD-1',
                        'Fix authentication session timeout',
                        'Resolve 401 when refresh token expires unexpectedly',
                        'HIGH', NOW() + INTERVAL '5 days', 1.0, NULL, NULL
                    ),
                    (
                        'c0000000-0000-0000-0000-000000000002'::uuid,
                        %s::uuid, %s::uuid, 'CARD-2',
                        'Setup CI/CD deployment pipeline',
                        'Automate workflows on GitHub Actions',
                        'MEDIUM', NOW() - INTERVAL '3 days', 2.0, NULL, NULL
                    ),
                    (
                        'c0000000-0000-0000-0000-000000000003'::uuid,
                        %s::uuid, %s::uuid, 'CARD-3',
                        'Design database schema for cards',
                        'Prisma schema definition and migration review',
                        'HIGH', NOW() - INTERVAL '7 days', 1.0, NULL, NULL
                    ),
                    (
                        'c0000000-0000-0000-0000-000000000004'::uuid,
                        %s::uuid, %s::uuid, 'CARD-4',
                        'Write API integration documentation',
                        'Draft OpenAPI schemas and copilot protocol',
                        'LOW', NOW() + INTERVAL '10 days', 1.0, NULL, NULL
                    ),
                    (
                        'c0000000-0000-0000-0000-000000000005'::uuid,
                        %s::uuid, %s::uuid, 'CARD-5',
                        'Old deprecated legacy card',
                        'Old tasks from sprint 1',
                        'LOW', NULL, 2.0, NOW(), NULL
                    );
                """,
                (
                    TEST_BOARD_ID,
                    list_in_progress,
                    TEST_BOARD_ID,
                    list_in_progress,
                    TEST_BOARD_ID,
                    list_done,
                    TEST_BOARD_ID,
                    list_todo,
                    TEST_BOARD_ID,
                    list_todo,
                ),
            )
            print("Successfully seeded test board fixture:")
            print(f"  Board ID: {TEST_BOARD_ID} ('Sprint 3 - Core Features')")
            print("  Lists: Backlog (TODO), Developing (IN_PROGRESS), Finished (DONE)")
            print("  Cards: 4 active cards, 1 archived card")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-db-name",
        default=os.environ.get(CONFIRM_TEST_DB_ENV, ""),
        help="Confirmed target test database name",
    )
    parser.add_argument(
        "--confirm-schema",
        default=os.environ.get(CONFIRM_TEST_SCHEMA_ENV, ""),
        help="Confirmed target test schema (optional)",
    )
    parser.add_argument("--database-url", help="Database connection URL")
    args = parser.parse_args()

    load_local_env(_REPO_ROOT / ".env")
    url = args.database_url or os.environ.get("DATABASE_URL")
    if not url:
        print("ERROR: DATABASE_URL not set in environment or .env", file=sys.stderr)
        sys.exit(1)
    seed_test_board(
        url,
        expected_db=args.confirm_db_name or None,
        expected_schema=args.confirm_schema or None,
    )


if __name__ == "__main__":
    main()
