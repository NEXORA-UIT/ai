# Gemini embedding

Runtime dùng `GeminiEmbedder` trong `src/embedding/gemini.py`; protocol nhẹ ở
`embedder.py` không import model local. Model cố định `gemini-embedding-001`,
`output_dimensionality=1024`, mỗi vector được L2-normalize và kiểm tra hữu hạn.
Document dùng RETRIEVAL_DOCUMENT; query dùng RETRIEVAL_QUERY. Không fallback model.
Chỉ retry429/5xx, tối đa3 attempts, backoff1s/2s; request15s và batch50s.

Chunking dùng tiktoken cl100k_base,512/64; giữ offset ký tự Unicode trong cleaned
text, không decode lát token thành text. PDF/DOCX qua Tika, TXT/MD đọc UTF-8.
Fingerprint gồm provider/model/revision/task/tokenizer/version/chunk config; dữ
liệu BGE cũ phải reindex chủ động trước khi hỏi đáp, không trộn vector cùng chiều.

```powershell
uv run python -m scripts.ingestion.preview --file sample_policy.txt --chunk
uv run python -m scripts.ingestion.preview --file sample_policy.txt --embed --json
```

Chỉ `--embed` mới cần `GEMINI_API_KEY`; không có tham số CPU/CUDA hoặc tải weights.
Preview mặc định không xuất toàn bộ vector; muốn xuất dùng `--export-vectors`.
Các helper đóng adapter sau công việc; import/health không khởi tạo SDK client.

Xem [testing](../testing.md) để chạy smoke cloud opt-in và
[handover](../../handovers/2026-12-12-ai-issue-6-backend.md) để reindex từng board.
