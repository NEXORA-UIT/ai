# Báo cáo Đánh giá RAG & Đối chứng A/B (`NEXORA-UIT/ai#12`)

- **Dataset:** `nexora-srs-v1` (20 câu answerable + 5 câu negative/unanswerable)
- **Embedding:** `gemini-embedding-001`
- **LLM:** `gemini-3.5-flash-lite`
- **Môi trường / ngày chạy:** `2026-12-19T13:31:30+00:00`
- **Git SHA:** `d4ed120`

> **Lưu ý phạm vi môi trường:** Retrieval được đo trên **hybrid in-memory** (BM25 + Dense Cosine + RRF top-3 dùng vector thật từ `gemini-embedding-001`) do Docker/PostgreSQL pgvector không chạy trên máy local. Số liệu `p95 retrieval_ms` in-memory **không thay thế** benchmark trên PostgreSQL pgvector production.

## 1. Bảng so sánh đối chứng A/B (`LOW` vs `MEDIUM`)

| Metric | Mục tiêu (Target) | `thinking_level=LOW` | `thinking_level=MEDIUM` |
| --- | --- | --- | --- |
| `context_precision_at_3` | `>= 0.85` | 1.0 (PASS) | 1.0 (PASS) |
| `recall_at_3` | `>= 0.8` | 1.0 (PASS) | 1.0 (PASS) |
| `hit_rate_at_3` | `>= 0.9` | 1.0 (PASS) | 1.0 (PASS) |
| `faithfulness` | `>= 0.92` | 1.0 (PASS) | 1.0 (PASS) |
| `negative_refusal_rate` | `== 1.0` | 1.0 (PASS) | 1.0 (PASS) |
| `answer_relevance` | `>= 0.85` | 0.952 (PASS) | 0.9287 (PASS) |
| `p95_retrieval_ms` | `<= 350.0` | 6.126 (PASS) | 6.126 (PASS) |
| `p95_llm_ttft_ms` | `<= 1800.0` | 901.996 (PASS) | 2349.748 (BELOW_TARGET) |
| `p95_e2e_ms` | `<= 5000.0` | 1592.224 (PASS) | 3088.628 (PASS) |

## 2. Phân tích ca thất bại / dưới ngưỡng — `LOW`
- **Câu #9** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Công cụ get_board_quick_notes trả về mặc định và tối đa bao nhiêu ghi chú?
- **Câu #11** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Pipeline RAG của Nexora dùng model embedding nào và bao nhiêu chiều vector?
- **Câu #17** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Kênh realtime của Nexora dùng công nghệ nào và có dùng Socket.IO không?

## 2. Phân tích ca thất bại / dưới ngưỡng — `MEDIUM`
- **Câu #6** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Khi nào một Card bị chặn không được chuyển sang trạng thái DONE?
- **Câu #9** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Công cụ get_board_quick_notes trả về mặc định và tối đa bao nhiêu ghi chú?
- **Câu #11** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Pipeline RAG của Nexora dùng model embedding nào và bao nhiêu chiều vector?
- **Câu #17** (`answered`, answerable=True, refused=False, faithfulness=1.0, relevance=0.6667): Kênh realtime của Nexora dùng công nghệ nào và có dùng Socket.IO không?

## 3. Lệnh tái lập

```sh
uv run --locked python evaluation/run_benchmark.py --modes low,medium --delay-seconds 4.5 --output-dir docs/evidence/2026-12-19-ai-issue-12
```
