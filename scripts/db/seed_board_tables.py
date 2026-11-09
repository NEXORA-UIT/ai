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


def seed_test_board(db_url: str) -> None:
    parsed = urlparse(db_url)
    db_name = parsed.path.lstrip("/")
    print(f"Connecting to database host={parsed.hostname}, db={db_name}...")

    with psycopg.connect(
        db_url,
        autocommit=True,
        connect_timeout=DATABASE_BOOTSTRAP_CONNECT_TIMEOUT_SECONDS,
    ) as conn:
        with conn.cursor() as cur:
            # 1. Ensure tables exist
            cur.execute(DDL)

            # 2. Cleanup fixture records for test board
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


if __name__ == "__main__":
    load_local_env(_REPO_ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("ERROR: DATABASE_URL not set in environment or .env", file=sys.stderr)
        sys.exit(1)
    seed_test_board(url)
