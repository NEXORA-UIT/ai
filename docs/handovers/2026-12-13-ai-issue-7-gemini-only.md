# AI #7 — bàn giao Gemini-only

Người2 triển khai repo AI; không sửa repo Backend/Frontend trong phần này.

- Default RAG/Agent: `gemini-4-hydrogen`, thinking medium, chỉ Gemini. Không fallback Groq/DeepSeek, không retry/backoff tự động; SDK attempts1 và automatic function calling/continuation disabled.
- Backend và Frontend cần đặt HTTP timeout ngoài AI thành60s trong phần việc của owner tương ứng. Đây là yêu cầu bàn giao, chưa khẳng định hai repo đã cấu hình. LLM30s là active time qua nhiều calls, không phải SLA toàn request/tool/DB.
- Thiếu key hoặc cấu hình model khác Hydrogen: configuration503. Key không rỗng nhưng sai/bị thu hồi chỉ được phát hiện khi gọi Google (ví dụ401/403), theo provider failure: RAG502 hoặc Agent model_error. RAG có evidence nhưng Gemini lỗi:502 với detail `AI is temporarily unavailable. Please try again.`. Không có evidence:200, refused true, citations rỗng, không gọi model.
- Agent giữ200 envelope và status/reason model_error/model_timeout/model_incomplete khi model lỗi; answer có safe unavailable text, citations/referenced_cards rỗng. Đừng hiển thị như trả lời có căn cứ hay đổi thành insufficient_evidence.
- Response thành công giữ answer Markdown string, citation IDs và [S1]/[C1]. Không cần đổi UI renderer trong #7; không strip references khi chuyển qua Backend.
- Chỉ server giữ GEMINI_API_KEY; Gemini chat model phải làHydrogen. Private env/key không được gửi cho client, log hoặc commit. Legacy keys không thay thế Gemini.
- Runner vẫn5 model calls/3 tools/1 correction/40s; không áp dụng bounds8/6/60 của issue#9 trong #7. Correction cho valid ModelReply/tool args không phải transport retry.

Kiểm tra [evidence](../evidence/2026-12-13-ai-issue-7/README.md) trước nghiệm thu. Smoke dùng Google thật với nguồn/thẻ fixture tổng hợp; không chứng minh Backend/DB/Tika thật. Test lỗi/timeout không được ghi là happy-path PASS. Chưa push hoặc tạo PR nếu chưa có chỉ thị riêng.
