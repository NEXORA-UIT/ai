"""Interactive and automated test script for Nexora Multi-Tool Agent."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.local_env import load_local_env  # noqa: E402
from src.agent.service import chat_with_agent  # noqa: E402

DEFAULT_BOARD_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def run_query(q: str, board_id: str = DEFAULT_BOARD_ID) -> None:
    print(f"\n[?] Câu hỏi: {q}")
    print("    Đang xử lý qua Multi-Tool Agent (Groq + Neon DB)...")
    res = chat_with_agent(question=q, board_id=board_id)
    print(f"    Trạng thái:   {res.status} ({res.reason_code})")
    print(f"    Câu trả lời:\n{res.answer}\n")
    if res.referenced_cards:
        print("    Thẻ tham chiếu (referenced_cards):")
        for c in res.referenced_cards:
            print(f"      * {c.label}: {c.title} (ID: {c.card_id})")
    if res.citations:
        print("    Tài liệu trích dẫn (citations):")
        for s in res.citations:
            print(f"      * {s.label}: Chunk {s.chunk_id} (Page: {s.page_number})")
    print("-" * 60)


def main() -> None:
    load_local_env(_REPO_ROOT / ".env")
    print("=" * 60)
    print("  NEXORA AI COPILOT - MULTI-TOOL READ OPERATIONS TESTER")
    print("=" * 60)
    print(f"Target Test Board ID: {DEFAULT_BOARD_ID}")
    print("-" * 60)

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_query(query)
        return

    sample_questions = [
        "Tóm tắt cho tôi tình hình Board: có bao nhiêu task, task quá hạn?",
        "Tìm cho tôi các task liên quan đến CI/CD pipeline",
        "Tìm cho tôi các task về blockchain",
    ]

    print("Chạy 3 kịch bản kiểm thử mẫu của Phase 1:")
    for q in sample_questions:
        run_query(q)


if __name__ == "__main__":
    main()
