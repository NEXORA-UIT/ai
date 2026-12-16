# AI #7 — Gemini Hydrogen cho RAG và Agent

**APPROVED v0.5.** Người dùng đã duyệt thay đổi trong chat: chỉ dùng Gemini, Gemini lỗi thì báo lỗi ngay, bỏ fallback; vẫn test có bằng chứng, review trước commit, chưa push/PR. v0.5 thay thế chính sách nhiều provider của v0.4. Các bằng chứng Task1/2 là lịch sử tại commit tương ứng.

Issue: https://github.com/NEXORA-UIT/ai/issues/7 . Người2 sở hữu repo AI; Backend/Frontend60s chỉ là bàn giao cho owner.

## 1. Mục tiêu và phạm vi

Thay LLM mặc định trong RAG và Agent đọc Board bằng `gemini-4-hydrogen`, thinking `medium`. Giữ chức năng hiện có, đúng nội dung, đúng nguồn và đúng Board; không bắt kết quả giống từng chữ. Trả lời dễ đọc bằng Markdown, theo ngôn ngữ người hỏi, giữ nguyên tên thẻ/trạng thái và `[S1]`/`[C1]`.

Không thêm API/tool, mutation/HITL, history nhiều câu, SSE, UI, thuật toán top5/hạn3ngày, schema DB, retrieval/embedding, Repo Reader hoặc Golden Dataset. Chỉ runner thực thi tools có sẵn; không bật Google Search/code execution/native tools mới.

## 2. Quyết định hiện hành

| Nội dung | Quyết định đã duyệt |
| --- | --- |
| LLM | Chỉ `gemini-4-hydrogen`, thinking `medium`; không tự đổi model |
| Lỗi Gemini | Dừng yêu cầu và trả lỗi có kiểm soát; không chuyển Groq/DeepSeek |
| Retry | Một attempt mỗi logical model call, kể cả HTTP429/5xx; không retry/backoff tự động |
| Budget | Tổng tối đa30s active LLM time/câu hỏi qua mọi model calls; không tính tool/retrieval gaps |
| Thiếu key | `GEMINI_API_KEY` trống là lỗi cấu hình khi cần LLM; key provider khác không được thay thế |
| Request mới | Session/budget mới; câu trước lỗi không chặn câu sau |
| Trong request | Dùng lại tool results/references, không đọc lại tool để chữa lỗi model; lỗi là terminal |
| Trình bày | Markdown trong answer string, không wrap JSON trong fence; giữ references và ngôn ngữ |
| Timeout ngoài AI | Bàn giao Backend/Frontend60s, không sửa hai repo trong #7 |

Thay đổi chỉ áp dụng LLM chat/Agent của #7; không thay policy embedding/retry của #6. Không sửa/xóa adapter Groq/DeepSeek legacy hiện có trong đợt điều chỉnh này; chúng không được nối làm fallback của session Gemini. Khi Task4 hoàn tất, cả hai default service chỉ dùng Gemini; legacy public/injected clients giữ tương thích.

## 3. Baseline và tiến độ

- Base staging `4fe136d0b250474ed76d7f3fc1bc902abc3ad396`: default Agent còn Groq, default RAG còn DeepSeek, chưa nối Gemini.
- Task1 commit `f027e93`: session/budget và policy nhiều provider theo v0.4.
- Task2 commit `4e472c6`: Gemini adapter và SDK2.34.0; 29 adapter tests, full691pass37skip tại thời điểm đó.
- Điều chỉnh A hoàn thành tại `f746255`: bỏ cursor/fallback, session chỉ nhận Gemini, thay tests policy cũ và ghi evidence riêng.
- Task3 cũ (Groq/DeepSeek fallback adapters) **CANCELLED** theo chỉ thị mới; không triển khai.
- Task4: default RAG/Agent đã nối Gemini, được xác minh offline; xem task4-results.md. Task5 từng có timeout/503; lượt mới với production diagnostics đã2pass, verified source/card và returnedHydrogen. Giữ bằng chứng các lượt thất bại vì độ trễ vẫn biến động; không suy ra production ổn định hay Backend/DB thật đã kiểm thử. Lượt này đã xác minh model trả vềHydrogen; chưa khẳng định deployment readiness hay tính ổn định.
- Worktree `C:/Users/ADMIN/.codex/worktrees/nexora-ai7/ai`, branch `feat/ws2-gemini-llm`. Giữ các worktree khác và nhánh #6/PR13 nguyên trạng. Không nhập code #6 chưa merge; không gỡ model local ngoài phạm vi #7.

## 4. Thiết kế

### Session và budget

`RequestLlmSession(factory: ProviderFactory | None, *, budget: LlmBudget)` cung cấp `complete(request)->ModelReply`. Chỉ một factory tên Gemini; None biểu diễn thiếu key. Không nhận danh sách provider, không có thứ tự/cursor/retryable-policy.

Factory được khởi tạo lazy, không gửi API; adapter được dùng cho các logical calls trong request, mỗi attempt sở hữu và đóng client riêng. Không cache session/history/budget toàn cục. Sau lỗi không gọi lại trong cùng session; câu hỏi mới có session riêng. Injection model/client trong các tests cũ vẫn hoạt động.

`LlmBudget(max_seconds=30.0, clock=monotonic)` cộng elapsed serialization/setup/network/parse từng lần gọi LLM; không trừ retrieval/tool gaps. Timeout không vượt remaining; cạn budget không gọi cloud. Async SDK dưới synchronous facade có cancellation, chờ cleanup, bỏ kết quả đến muộn; không để background request chạy tiếp sau khi trả timeout. Giữ runner5 model calls/3 tool calls/1 correction/40s và các scope/source validators hiện có.

### Gemini adapter

Google GenAI SDK `>=2.34,<3`, hiện khóa2.34.0. GenerateContent không streaming; RAG JSON schema answer/cited_chunk_ids, Agent function declarations từ tool allowlist. Tắt SDK retry (attempts1), automatic function calling và automatic continuation. Caps output2048 cho RAG/4096 cho Agent. Không dùng thinking_budget cũ hay long decode.

Bảo toàn native parts/thought signatures trong cùng request, không sửa signature/native optional IDs; runner có thể có internal correlation ID khi native ID vắng. Ownership `gemini` cho opaque metadata; dữ liệu này không vào DTO public/log hoặc request khác. Tool results giữ nguyên labels/call IDs. Foreign legacy metadata không được gửi sang Gemini. Parallel/malformed tool calls theo policy runner hiện có, không tự execute/correct thêm trong adapter.

### Lỗi và public contracts

- HTTP429/5xx cũng là lỗi terminal; giữ typed status nội bộ để wrapper xử lý, không phân loại bằng text SDK exception.
- `LlmConfigurationError(missing_credentials|invalid_provider_config)`, `LlmHttpError(status)`, `LlmProtocolError`, `LlmTransportError`, `LlmUnavailableError`, `LlmBudgetExceeded(TimeoutError)` và ModelIncompleteError giữ vai trò tách lỗi.
- Thiếu/sai cấu hình giữ configuration503 khi cần model. RAG không có evidence vẫn refusal trước cloud. Lỗi Gemini không được giả là insufficient evidence.
- RAG provider failure qua AnswerProviderError → HTTP502; Agent giữ envelope/status model_error/model_timeout/model_incomplete/budget_exhausted hiện có. Controlled unavailable copy dùng English theo contract sản phẩm, ví dụ `AI is temporarily unavailable. Please try again.`; không lộ key/raw SDK response/thoughts.
- JSON sai/unknown citation/tool args sai vẫn đi qua validation/correction hiện có. SDK/session không retry tự động hoặc mở provider khác để sửa format. Một ModelReply hợp lệ nhưng yêu cầu tool/arguments sai vẫn được runner xử lý bằng tối đa1 correction hiện có, trong cùng budget; đây là logical call theo policy runner, không phải retry transport. Adapter protocol/HTTP/timeout failure vẫn terminal. Không thêm DTO/status/endpoint/UI.

## 5. Contract module

| Module | Trách nhiệm |
| --- | --- |
| `src/providers/llm/contracts.py` | ProviderName chỉ Gemini, LlmRequest, ProviderFactory, AsyncLlmProvider, typed failures |
| `src/providers/llm/budget.py` | Budget active30s và clock injection |
| `src/providers/llm/session.py` | Một provider lazy, sync facade/cancellation, không chạy tool |
| `src/providers/gemini/client.py` | Payload/parser, native parts/signatures, owned client |
| `src/providers/llm/factory.py` (Task4) | `create_llm_session(*, clock=monotonic, provider=None)`, đọc Gemini env lúc gọi |
| `src/providers/llm/adapters.py` (Task4) | SessionModel/SessionAnswerClient cho existing protocols |

`LlmRequest(kind: Literal['rag','agent'], messages: tuple[Message,...], tools=(), response_schema=None)` frozen, tách output mode. Protocol `async generate(request, *, timeout_seconds)->ModelReply`. Factory `ProviderFactory(name: Literal['gemini'], create)`; tạo client ở attempt, không import/startup.

## 6. Cấu hình và tích hợp còn lại

`GEMINI_API_KEY`, `GEMINI_CHAT_MODEL=gemini-4-hydrogen`. Model khác là lỗi cấu hình, không downgrade. Groq/DeepSeek env legacy không tham gia lựa chọn provider mới. Không xóa private env/key của người dùng. Board-provider env/precedence không đổi. Không có key thì health/import không gọi thử cloud.

Task4 tạo session sau retrieval cho RAG, một session quanh runner cho Agent; preserve injection và public contracts. Chỉnh prompt mâu thuẫn plain-text để hỗ trợ Markdown, giữ chống prompt injection và validators. Backend/Frontend timeout60s chỉ ghi bàn giao; LLM30s không phải SLA cho toàn tool/DB request.

## 7. Kiểm thử và nghiệm thu

1. Session Gemini-only: HTTP401/403/404/429/5xx, protocol/transport/timeout/incomplete đều dừng sau một attempt; không retry trong session đã lỗi; request mới có thể thành công. Không nhận Groq/DeepSeek hoặc chuỗi factories.
2. Giữ tests budget cumulative/excluded tool gap, no reset, late response/cancellation/client cleanup, concurrent independent sessions, canonical history và outer runner deadline.
3. SDK serialization: Hydrogen/MEDIUM, JSON schema hoặc tools, native signatures, attempts1/no automatic execution/continuation; local drip HTTP chứng minh elapsed cancellation. Đây chưa là cloud success.
4. Task4 regression đúng nguồn/Board, Markdown, no-evidence/no-call, missing-key config và provider failure khác refusal. Task5 smoke opt-in Google thật bằng fixture tổng hợp; không gửi dữ liệu nhóm, không log secrets/native response.
5. Ruff, format Python diff, uv lock, full pytest, audit trước commit; evidence lệnh/exit/pass/fail/skip và review độc lập. Audit baseline phải báo thật, không coi skip/block là pass. Không sửa dependency ngoài scope để che audit.
6. Chỉ commit local sau review; không push/PR khi chưa được phép. Không đóng issue #7 chỉ từ offline adapter tests.

## 8. Phê duyệt và tài liệu tham khảo

v0.4 đã duyệt trước Task1/2. Người dùng sau đó duyệt v0.5 Gemini-only và yêu cầu cập nhật spec/plan rồi triển khai; quyết định mới thay thế mọi yêu cầu fallback/lazy backup validation/cross-provider chain trước đây. Không cần duyệt lại thay đổi đã được chỉ thị rõ.

- https://docs.cloud.google.com/gemini/platform/models/guides/gemini-4-hydrogen
- https://googleapis.github.io/python-genai/
- https://aistudio.google.com/api-reference/generate-content
- https://protobuf.dev/programming-guides/json/

Bằng chứng v0.4 được giữ nguyên để đối chiếu commit lịch sử; bằng chứng điều chỉnh A và source hiện tại quyết định policy mới.

## Approved diagnostic follow-up

User approved safe opt-in timing summaries while keeping Hydrogen/MEDIUM/30s.
GEMINI_DIAGNOSTICS=1 enables INFO logs; default0. Bound phase names/fields,
per-attempt random correlation ID, kind, status, elapsed/remaining timeout and
outcome only. No prompts, answers, headers, URL/query, key, exception text,
tool results or native signatures. Preserve SDK payload/retry/cancellation and
public response contracts; log handlers must not mask a completion/error.
