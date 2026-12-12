"""Live Board isolation with the independent Prisma Card/List foreign keys.

Set TEST_BOARD_DATABASE_URL to a disposable nexora_ai_retrieval_test database.
Every run owns and removes only its unique schema; no project schema is seeded.
"""

import os
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from src.agent.postgres_board_provider import PostgresBoardDataProvider

A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
LIST_A = "11111111-1111-1111-1111-111111111111"
LIST_B = "22222222-2222-2222-2222-222222222222"


@pytest.fixture(scope="module")
def isolated_provider():
    database_url = os.environ.get("TEST_BOARD_DATABASE_URL")
    if not database_url:
        pytest.skip(
            "TEST_BOARD_DATABASE_URL must name a disposable Board test database"
        )
    if conninfo_to_dict(database_url).get("dbname") != "nexora_ai_retrieval_test":
        pytest.fail("Refusing to seed anything except nexora_ai_retrieval_test")
    schema = f"board_scope_test_{uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as setup:
        setup.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    scoped_url = make_conninfo(database_url, options=f"-csearch_path={schema}")
    try:
        with psycopg.connect(scoped_url) as conn:
            conn.execute("""
                CREATE TABLE "Board" (
                    "id" uuid PRIMARY KEY, "name" text NOT NULL,
                    "archivedAt" timestamptz
                );
                CREATE TABLE "List" (
                    "id" uuid PRIMARY KEY,
                    "boardId" uuid NOT NULL REFERENCES "Board"("id"),
                    "name" text NOT NULL, "statusGroup" text NOT NULL,
                    "position" integer NOT NULL, "archivedAt" timestamptz
                );
                CREATE TABLE "Card" (
                    "id" uuid PRIMARY KEY,
                    "boardId" uuid NOT NULL REFERENCES "Board"("id"),
                    "listId" uuid NOT NULL REFERENCES "List"("id"),
                    "title" text NOT NULL, "description" text,
                    "priority" text NOT NULL, "dueDate" timestamptz,
                    "position" integer NOT NULL, "createdAt" timestamptz DEFAULT NOW(),
                    "archivedAt" timestamptz, "deletedAt" timestamptz
                );
            """)
            for board, list_id, name in ((A, LIST_A, "A"), (B, LIST_B, "B")):
                conn.execute(
                    'INSERT INTO "Board" ("id", "name") VALUES (%s, %s)', (board, name)
                )
                conn.execute(
                    """
                    INSERT INTO "List" (
                        "id", "boardId", "name", "statusGroup", "position"
                    )
                    VALUES (%s, %s, %s, 'TODO', 1)
                """,
                    (list_id, board, f"Private List {name}"),
                )
            # Valid cards plus mismatched Card/List pairs in both directions.
            relations = ((A, LIST_A), (B, LIST_B), (A, LIST_B), (B, LIST_A))
            for pair, (board, list_id) in enumerate(relations):
                for future in (0, 1):
                    card_number = pair * 2 + future + 1
                    conn.execute(
                        """
                        INSERT INTO "Card" (
                            "id", "boardId", "listId", "title", "priority",
                            "dueDate", "position"
                        ) VALUES (
                            %s, %s, %s, %s, 'HIGH', NOW() + %s * INTERVAL '1 day', %s
                        )
                    """,
                        (
                            UUID(int=card_number),
                            board,
                            list_id,
                            f"Card {card_number}",
                            1 if future else -1,
                            card_number,
                        ),
                    )
        yield PostgresBoardDataProvider(scoped_url)
    finally:
        with psycopg.connect(database_url, autocommit=True) as cleanup:
            cleanup.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


@pytest.mark.database
@pytest.mark.parametrize("board,base", [(A, 1), (B, 3)])
@pytest.mark.parametrize(
    "overdue,offsets", [(None, (0, 1)), (True, (0,)), (False, (1,))]
)
def test_search_excludes_mismatched_card_list_board_relations(
    isolated_provider, board, base, overdue, offsets
):
    result = isolated_provider.search_board_cards(board, is_overdue=overdue)
    assert [c.id for c in result.cards] == [
        str(UUID(int=base + offset)) for offset in offsets
    ]
    assert result.total_count == len(offsets)
    assert result.has_more is False
    expected_list = "Private List A" if board == A else "Private List B"
    assert {c.list_name for c in result.cards} == {expected_list}


@pytest.mark.database
@pytest.mark.parametrize("board", [A, B])
def test_summary_excludes_other_board_cards_linked_to_requested_lists(
    isolated_provider, board
):
    summary = isolated_provider.get_board_summary(board)
    assert summary.total_cards == 2
    assert summary.status_counts == {"TODO": 2}
    assert [item.card_count for item in summary.lists] == [2]


@pytest.mark.database
@pytest.mark.parametrize("board", [A, B])
def test_overdue_count_excludes_requested_cards_linked_to_foreign_lists(
    isolated_provider, board
):
    assert isolated_provider.get_board_summary(board).overdue_cards == 1
