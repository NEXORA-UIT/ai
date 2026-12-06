(
    "Interactive CLI tool to test BGE-M3 dense retrieval search "
    "against PostgreSQL/pgvector."
)

import argparse
import os
import sys
from pathlib import Path

# Reconfigure stdout for Windows console UTF-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_env() -> None:
    """Load key-value pairs from .env into os.environ if present."""
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k and k not in os.environ:
                os.environ[k] = v


def main() -> int:
    _load_env()

    db_url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db_url:
        print("Lỗi: Không tìm thấy DATABASE_URL hoặc TEST_DATABASE_URL trong .env")
        return 1

    os.environ["DATABASE_URL"] = db_url

    parser = argparse.ArgumentParser(
        description=(
            "Truy vấn tìm kiếm ngữ nghĩa (Dense Retrieval) với BGE-M3 và pgvector."
        )
    )
    parser.add_argument(
        "question",
        type=str,
        help="Câu hỏi hoặc từ khóa ngữ nghĩa cần tìm kiếm.",
    )
    parser.add_argument(
        "--board-id",
        type=str,
        default="11111111-1111-1111-1111-111111111111",
        help=(
            "UUID của Board cần tìm kiếm (mặc định: board thư viện mẫu "
            "11111111-1111-1111-1111-111111111111)."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Số lượng chunks liên quan nhất cần trả về (mặc định: 3).",
    )

    args = parser.parse_args()

    from src.ingestion.storage import DocumentStorage

    from src.retrieval.dense import search_by_text

    storage = DocumentStorage(database_url=db_url)

    print("=" * 60)
    print("NEXORA RAG - BGE-M3 DENSE RETRIEVAL")
    print("=" * 60)
    print(f"Câu hỏi:   \"{args.question}\"")
    print(f"Board ID:  {args.board_id}")
    print(f"Top-K:     {args.top_k}")
    print("-" * 60)
    print("Đang mã hóa câu hỏi bằng BGE-M3 và truy vấn pgvector...")

    try:
        results = search_by_text(
            question=args.question,
            board_id=args.board_id,
            top_k=args.top_k,
            storage=storage,
        )
    except Exception as exc:
        print(f"Lỗi khi tìm kiếm: {exc}")
        return 1

    if not results:
        print("\nKhông tìm thấy chunk nào phù hợp thuộc Board ID này.")
        print("(Gợi ý: Kiểm tra xem Board ID đã có tài liệu ở trạng thái READY chưa).")
        return 0

    print(f"\nTìm thấy {len(results)} chunks phù hợp nhất:\n")
    for rank, r in enumerate(results, 1):
        similarity = 1.0 - r.cosine_distance
        print(f"[{rank}] Tệp: {r.file_name} | Chunk #{r.chunk_index}")
        print(
            f"    Khoảng cách Cosine: {r.cosine_distance:.4f} | "
            f"Độ tương đồng (Similarity): {similarity:.2%}"
        )
        print(
            f"    Vị trí ký tự: [{r.start_offset}, {r.end_offset}) | "
            f"Trang: {r.page_number}"
        )
        print(f"    Document ID:  {r.document_id}")
        print("    Nội dung:")
        print(f"    \"\"\"{r.content.strip()[:250]}...\"\"\"")
        print("-" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
