from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

from src.agent.board_provider import BoardDataProvider
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.persistence.config import DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS


class PostgresBoardDataProvider(BoardDataProvider):
    """PostgreSQL implementation of BoardDataProvider conforming to Prisma schema."""

    def __init__(self, db_url: str) -> None:
        if not isinstance(db_url, str) or not db_url.strip():
            raise ValueError("db_url is required")
        self._db_url = db_url

    def get_board_summary(self, board_id: str) -> BoardSummary:
        with psycopg.connect(
            self._db_url,
            connect_timeout=DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS,
            row_factory=dict_row,
        ) as conn:
            with conn.cursor() as cur:
                # 1. Fetch board
                cur.execute(
                    """
                    SELECT "id"::text, "name"
                    FROM "Board"
                    WHERE "id" = %(board_id)s::uuid
                      AND "archivedAt" IS NULL;
                    """,
                    {"board_id": board_id},
                )
                board_row = cur.fetchone()
                if not board_row:
                    raise ValueError(f"Board {board_id} not found or archived")

                # 2. Fetch list summaries with active card counts
                cur.execute(
                    """
                    SELECT
                        l."id"::text,
                        l."name",
                        l."statusGroup",
                        COUNT(c."id")::int AS card_count
                    FROM "List" l
                    LEFT JOIN "Card" c ON c."listId" = l."id"
                        AND c."boardId" = %(board_id)s::uuid
                        AND c."archivedAt" IS NULL
                        AND c."deletedAt" IS NULL
                    WHERE l."boardId" = %(board_id)s::uuid
                      AND l."archivedAt" IS NULL
                    GROUP BY l."id", l."name", l."statusGroup", l."position"
                    ORDER BY l."position" ASC;
                    """,
                    {"board_id": board_id},
                )
                list_rows = cur.fetchall()

                # 3. Fetch overdue count
                cur.execute(
                    """
                    SELECT COUNT(c."id")::int AS overdue_count
                    FROM "Card" c
                    JOIN "List" l ON c."listId" = l."id"
                    WHERE c."boardId" = %(board_id)s::uuid
                      AND l."boardId" = %(board_id)s::uuid
                      AND c."archivedAt" IS NULL
                      AND c."deletedAt" IS NULL
                      AND l."archivedAt" IS NULL
                      AND l."statusGroup" != 'DONE'
                      AND c."dueDate" IS NOT NULL
                      AND c."dueDate" < NOW();
                    """,
                    {"board_id": board_id},
                )
                overdue_row = cur.fetchone()
                overdue_count = overdue_row["overdue_count"] if overdue_row else 0

                lists = []
                status_counts: dict[str, int] = {}
                total_cards = 0
                for r in list_rows:
                    card_cnt = r["card_count"]
                    lists.append(
                        BoardListSummary(
                            id=r["id"],
                            name=r["name"],
                            status_group=r["statusGroup"],
                            card_count=card_cnt,
                        )
                    )
                    sg = r["statusGroup"]
                    status_counts[sg] = status_counts.get(sg, 0) + card_cnt
                    total_cards += card_cnt

                return BoardSummary(
                    board_id=board_row["id"],
                    title=board_row["name"],
                    total_cards=total_cards,
                    overdue_cards=overdue_count,
                    status_counts=status_counts,
                    lists=tuple(lists),
                )

    def search_board_cards(
        self,
        board_id: str,
        *,
        query: str | None = None,
        status_group: str | None = None,
        priority: str | None = None,
        is_overdue: bool | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> CardSearchResult:
        clamped_limit = min(max(limit, 1), 200)
        clamped_offset = max(offset, 0)
        params: dict[str, object] = {
            "board_id": board_id,
            "fetch_limit": clamped_limit + 1,
            "fetch_offset": clamped_offset,
        }

        where_clauses = [
            'c."boardId" = %(board_id)s::uuid',
            'l."boardId" = %(board_id)s::uuid',
            'c."archivedAt" IS NULL',
            'c."deletedAt" IS NULL',
            'l."archivedAt" IS NULL',
        ]

        if query and query.strip():
            words = [w.strip() for w in query.strip().split() if w.strip()]
            for idx, word in enumerate(words):
                param_key = f"q_{idx}"
                where_clauses.append(
                    f'(c."title" ILIKE %({param_key})s OR '
                    f'c."description" ILIKE %({param_key})s)'
                )
                params[param_key] = f"%{word}%"

        if status_group and status_group.strip():
            where_clauses.append('l."statusGroup" = %(status_group)s')
            params["status_group"] = status_group.strip()

        if priority and priority.strip():
            where_clauses.append('c."priority" = %(priority)s')
            params["priority"] = priority.strip()

        if is_overdue is True:
            where_clauses.append(
                "l.\"statusGroup\" != 'DONE' AND "
                'c."dueDate" IS NOT NULL AND c."dueDate" < NOW()'
            )
        elif is_overdue is False:
            where_clauses.append(
                "(l.\"statusGroup\" = 'DONE' OR "
                'c."dueDate" IS NULL OR c."dueDate" >= NOW())'
            )

        where_sql = " AND ".join(where_clauses)
        sql = f"""
            SELECT
                c."id"::text,
                c."title",
                c."priority",
                l."statusGroup",
                l."name" AS list_name,
                c."dueDate"::text,
                (
                    l."statusGroup" != 'DONE' AND
                    c."dueDate" IS NOT NULL AND
                    c."dueDate" < NOW()
                ) AS is_overdue,
                COUNT(*) OVER()::int AS full_count
            FROM "Card" c
            JOIN "List" l ON c."listId" = l."id"
            WHERE {where_sql}
            ORDER BY c."position" ASC, c."createdAt" ASC, c."id" ASC
            LIMIT %(fetch_limit)s
            OFFSET %(fetch_offset)s;
        """

        with psycopg.connect(
            self._db_url,
            connect_timeout=DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS,
            row_factory=dict_row,
        ) as conn:
            with conn.cursor() as cur:
                # 1. Check board existence and archive status
                cur.execute(
                    """
                    SELECT "id"::text
                    FROM "Board"
                    WHERE "id" = %(board_id)s::uuid
                      AND "archivedAt" IS NULL;
                    """,
                    {"board_id": board_id},
                )
                if not cur.fetchone():
                    raise ValueError(f"Board {board_id} not found or archived")

                # 2. Execute card search
                cur.execute(sql, params)
                rows = cur.fetchall()

                if not rows:
                    return CardSearchResult(cards=(), total_count=0, has_more=False)

                total_count = rows[0]["full_count"]
                has_more = len(rows) > clamped_limit
                display_rows = rows[:clamped_limit]

                cards = tuple(
                    CardSummary(
                        id=r["id"],
                        title=r["title"],
                        priority=r["priority"],
                        status_group=r["statusGroup"],
                        list_name=r["list_name"],
                        due_date=r["dueDate"],
                        is_overdue=bool(r["is_overdue"]),
                    )
                    for r in display_rows
                )

                return CardSearchResult(
                    cards=cards,
                    total_count=total_count,
                    has_more=has_more,
                )
