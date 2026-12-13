# AI #7 — Gemini-only implementation plan

**APPROVED v0.5.** Người dùng cho bỏ fallback, cập nhật spec/plan và triển khai; test có bằng chứng, review trước mỗi commit, chưa push/PR. Thay thế v0.4; giữ số task cũ để tra cứu, không đánh số lại.

**Spec:** [Gemini-only design](../specs/2026-12-13-ai-issue-7-gemini-hydrogen-llm-design.md).

**Goal:** Gemini Hydrogen/MEDIUM cho RAG và Agent hiện có. Gemini lỗi thì dừng và trả lỗi có kiểm soát. Architecture: một session Gemini/budget30s mỗi request; async adapter dưới sync facade; giữ protocols/tools/validators/Board scope.

## Global constraints

- Chỉ Gemini; không triển khai adapter hoặc env selection Groq/DeepSeek dự phòng. Không retry/backoff model call tự động, kể cả429/5xx.
- Budget active LLM30s qua các logical calls, không tính retrieval/tool; giữ runner5/3/1/40s, output caps2048/4096 và existing correction policy.
- SDK attempts1, automatic function calling/continuation disabled; owned clients đóng khi success/error/cancel, không publish late results.
- References/native signatures/call IDs và injection boundaries giữ nguyên. Không thêm tool/API/UI/HITL/history/DB/embedding changes.
- Runner vẫn có tối đa1 correction cho ModelReply hợp lệ chứa yêu cầu tool/args sai; SDK/session không retry lỗi transport/protocol.
- Lỗi AI khác thiếu evidence; product controlled copy English, generated Markdown theo ngôn ngữ user.
- Từng phần RED→GREEN, evidence, review rồi commit local; không push/PR hoặc tự chuyển sang task tiếp theo trong cùng lần bàn giao.

## Tiến độ và lịch sử

### Task 1: Session/budget — COMPLETE ở v0.4, policy cập nhật bởi Điều chỉnh A

Commit `f027e93`. Bằng chứng [Task1](../../evidence/2026-12-13-ai-issue-7/task1-results.md) mô tả policy cũ tại commit đó, không là acceptance policy hiện hành.

### Task 2: Gemini adapter — COMPLETE

Commit `4e472c6`. SDK2.34.0, Hydrogen/MEDIUM, JSON/tool serialization/native signatures/client lifecycle. [Task2 evidence](../../evidence/2026-12-13-ai-issue-7/task2-results.md): 29 adapter tests, targeted71, full691pass37skip. Không phải live cloud smoke.

### Task 3: Groq/DeepSeek fallback adapters — CANCELLED

Không triển khai theo chỉ thị v0.5. Không xóa adapter legacy/private env; default runtime sẽ chuyển Gemini trong Task4. Hai main tasks còn lại là Task4/5; trước đó hoàn thành Điều chỉnh A nhỏ dưới đây.

### Điều chỉnh A: Bỏ fallback khỏi session — COMPLETE (local commit)

**Base:** `4e472c6`. **Files:** modify llm/contracts.py, llm/session.py, tests/providers/llm/test_session.py, các call sites trong tests/providers/gemini/test_client.py; update spec/plan/evidence. Không sửa Gemini SDK adapter hoặc service runtime ở phần này.

**Interface:** `ProviderName=Literal['gemini']`; bỏ PROVIDER_ORDER/retryable classification; `RequestLlmSession(factory: ProviderFactory | None, *, budget)` chỉ nhận Gemini factory hoặc None, không còn list/cursor. Future factory dùng provider injection đơn.

- [x] Ghi spec/plan v0.5 theo chỉ thị Gemini-only; lưu ruling/historical evidence, không sửa bằng chứng cũ thành policy mới.
- [x] Viết tests Gemini429/5xx terminal một attempt; session lỗi không retry; request mới có budget/provider riêng; từ chối Groq/DeepSeek/list và missing Gemini config. Chỉnh fixtures/call sites API mới, giữ coverage budget/cleanup/history/concurrency/runner deadline.
- [x] Run targeted RED trước implementation và ghi nguyên nhân đúng feature/policy.
- [x] Bỏ sequence/cursor/sorting/fallback loop, giữ typed failures/cancellation/charge elapsed, không làm mất HTTP status nội bộ. Không tự nối service Task4 sớm.
- [x] Run targeted GREEN + full regression; Ruff/format/lock/diff và audit môi trường, so với baseline. Ghi số test thay đổi do policy cũ được thay thế, không giả là tests mới chỉ cộng thêm.
- [x] Viết evidence điều chỉnh; review độc lập source/tests/docs, sửa blockers, commit `refactor(llm): remove fallback and use Gemini only`. Dừng sau phần này.

### Task 4: Nối Gemini vào RAG/Agent — COMPLETE (local commit)

**Files:** create llm/factory.py, llm/adapters.py; modify agent/service.py, answering/service.py, runner/system prompt/API error wording tối thiểu; service/API/reference tests.

- [x] RED: Gemini-only factory, missing/whitespace key config; legacy keys không thay thế; alternate model rejected. No network at import/health, no-evidence RAG no LLM call kể cả thiếu key.
- [x] RED: SessionModel/SessionAnswerClient giữ existing injection/contracts; một budget/session qua runner, references/source IDs/call IDs và Board isolation không đổi.
- [x] RED: Gemini429/5xx/transport/incomplete/timeout giữ public error contracts, không fallback/refusal/no-evidence giả. Controlled unavailable copy không chứa key/native response.
- [x] RED: Markdown/ngôn ngữ prompt, labels [S1]/[C1], unknown refs/UUID/foreign Board còn bị validators từ chối; không snapshot toàn text model.
- [x] Implement Gemini env factory và bridges. Tạo RAG session sau retrieval, Agent session quanh run; giữ5/3/1/40s, output2048/4096, existing JSON validation/correction và Board-provider precedence. Default paths không chọn Groq/DeepSeek; legacy public adapters/injection vẫn chạy tests cũ.
- [x] Chạy targeted API/agent/answering/provider tests, full regression, Ruff/format/lock/diff/audit; evidence và review trước commit `feat(llm): switch RAG and Agent to Gemini only`.

### Task 5: Smoke thật, tài liệu và bàn giao — BLOCKED (live acceptance)

Đã thử Google thật: lượt đầu RAG timeout30s, Agent503; lượt sau theo yêu cầu user với key tại worktree hiện tại cả hai timeout30s, 2fail/exit1. Read-only metadataGET200; chưa xác nhận generation thành công. Giữ nguyênHydrogen/MEDIUM/30s, không retry/fallback. Xem evidence/task5-results.md; chưa đóng issue. Tests/docs/import fix có thể commit local sau review, cloud happy-path acceptance vẫn chưa đạt.

**Files:** cloud/import tests; .env.example/compose/README/testing docs tối thiểu; evidence/handover. Không đổi embedding/schema/cleanup #6.

- [x] Tests opt-in guard RUN_CLOUD_TESTS=1, import/health không khởi tạo clients. Reuse marker/fixture #6 nếu đã merge; không duplicate cloud framework.
- [ ] Smoke Google thật khi có key/opt-in: RAG source fixture tổng hợp + validator và Agent tool→answer với Board fixture read-only/runner thật. Ghi model requested/returned, SDK, thinking/deadline và kết quả thật; không gửi dữ liệu nhóm/keys/thoughts ra log.
- [x] Thiếu key/quota/model thì ghi BLOCKED/SKIP/FAIL, không đổi model, không giả mock là cloud pass. Không cần Groq/DeepSeek keys/smoke. Không gây quota outage để test failure.
- [x] Nếu dependency #6/Backend/DB thật chưa có thì ghi integration pending; không nhập nguyên nhánh khác. Reuse native PG17/Tika fixtures khi phù hợp và được phép.
- [x] Cập nhật Gemini env/Compose/README; legacy env không là fallback. Bàn giao Backend/Frontend60s và unavailable-vs-no-evidence mapping cho owner, không sửa repo khác.
- [ ] Full gates, evidence, review toàn diff, commit `test(llm): verify Gemini and document integration evidence`. Không push/PR khi chưa được phép.

## Quality gate mỗi commit

`uv run ruff check .`; format-check các Python files trong diff; `uv lock --check`; `uv run pytest` (offline, không shared DB/paid providers); `uvx pip-audit --path .venv/Lib/site-packages --format json --output <ignored raw>`; `git diff --check`. Ghi command/exit/pass/fail/skip và reviewer verdict. Audit phải ghi rõ inherited/new findings; không tự nâng dependency ngoài scope.

Giữ raw logs ignored, public evidence sanitized, private env/worktrees không động đến. Mark complete sau tests/review và local commit thực tế; cập nhật ledger theo SHA. Không coi Task1/2 hoặc Điều chỉnh A là đã hoàn thành toàn issue #7.
