# AI #7 Gemini 4 Hydrogen LLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Người dùng chọn triển khai tuần tự, test có bằng chứng và reviewer trước mỗi commit.

**Status:** APPROVED v0.4 ngày13/12/2026, người dùng duyệt cả spec/plan và yêu cầu bắt đầu Task1 tuần tự, test có bằng chứng và review trước mỗi commit. Task1–2 complete; evidence và review đã đạt, commit local theo plan. Task3–5 chưa bắt đầu. Chưa cho phép push/PR.

**Goal:** Dùng gemini-4-hydrogen cho RAG/Agent, có fallback đúng policy và giữ chức năng, nguồn, Board scope hiện có.

**Architecture:** Giữ service/runner/validator và protocol public. Session riêng cho mỗi request điều phối các async provider adapters, budget30s và cursor chỉ tiến; bridge đồng bộ phục vụ RAG/Agent hiện tại. Không cho SDK thực thi tools.

**Tech Stack:** Python3.12, FastAPI, google-genai>=2.34,<3, HTTPX, uv/pytest/Ruff. Không thêm agent framework hoặc SDK Groq/DeepSeek.

**Spec:** [2026-12-13-ai-issue-7-gemini-hydrogen-llm-design.md](../specs/2026-12-13-ai-issue-7-gemini-hydrogen-llm-design.md).

## Global Constraints

- LLM chính `gemini-4-hydrogen`; Gemini → Groq → DeepSeek, bỏ provider không có key; không tự thay model chính.
- Request mới xét lại Gemini; cursor/provider session riêng, đã fallback không quay về provider trước trong request đó.
- Budget LLM tổng30s qua toàn request; không reset giữa logical calls/fallback. Không trừ tool/retrieval time; không gọi model sau cạn budget và không dùng response đến muộn.
- Chỉ HTTP429/5xx kích hoạt fallback. Format/JSON/refusal/incomplete/timeout/transport/config errors theo đường lỗi hiện có, không retry sang provider khác.
- Đã đồng ý: một attempt/provider/logical call; lỗi429/5xx chuyển ngay sang provider kế tiếp, không retry/backoff provider vừa lỗi. SDK attempts1, không reset budget.
- Thinking medium và budget LLM30s đã được duyệt cùng toàn bộ v0.4.
- Đã đồng ý: lazy validation backup; Gemini khỏe không bị chặn bởi Groq dự phòng sai cấu hình. Chỉ báo lỗi cấu hình Groq khi thật sự đến lượt dùng.
- Bảo toàn canonical tool history/call_id/source labels và same-provider native metadata. Chỉ runner thực thi tools, giữ5/3/1/40s hiện có.
- RAG answer/citation schema và Agent envelope/status giữ nguyên; không thêm endpoint, tool, UI, history nhiều câu, SSE, HITL hoặc DB migration.
- Markdown trong text, ngôn ngữ câu hỏi, giữ literals và references. Không thay controlled refusal/error copy ngoài phần bỏ tên provider hardcoded cần thiết.
- Product/API messages English; tài liệu trao đổi tiếng Việt; không đọc/in/commit secret hoặc dùng dữ liệu nhóm cho smoke.
- Mỗi phần: RED→GREEN, checks phù hợp, evidence, reviewer, xử lý findings rồi commit local. Không push/PR khi chưa được phép riêng cho #7.

## Review Focus

1. Cùng session qua nhiều model calls và fallback có giữ budget30s không, kể cả response nhỏ giọt vượt elapsed deadline? Tests sở hữu: Task1/2.
2. Gemini/Groq native history bị gửi sang provider khác hoặc signature bị mất: không chạy lại tool, không đổi references. Tests: Task2/3/4.
3. Một backup có key nhưng sai cấu hình không được chặn Gemini khỏe; thiếu tất cả key phải giữ configuration semantics và no-evidence no-call. Tests: Task1/4; policy lazy validation đã được đồng ý qua grill-me.
4. Gemini4 trả incomplete, parallel/invalid tool calls hoặc JSON sai có vô tình mở retry/fallback hoặc nới validators không? Tests: Task2/3/4.
5. Markdown/ngôn ngữ làm sai `[S1]`/`[C1]`, leaking UUID hoặc biến provider failure thành no-evidence/refusal: phải giữ provenance/error semantics. Tests: Task4/5.

## Chuẩn bị chỉ sau khi được duyệt

- [x] Xác nhận spec/plan final, ghi lại kết quả grill-me và execution scope; không lấy DRAFT làm authorization.
- [x] Đọc AGENTS.md/navigation guide có thật trong checkout, kiểm kê worktree và git status; không đổi/reset nhánh #6/PR#13.
- [x] Fetch staging và kiểm tra PR#13. Tạo `feat/ws2-gemini-llm` từ staging mới nhất, worktree `C:/Users/ADMIN/.codex/worktrees/nexora-ai7/ai`; dùng using-git-worktrees và attach checkout vào chat theo Desktop instructions.
- [x] Copy hai tài liệu đã duyệt vào docs/superpowers của worktree mới; không biến draft chung thành commit trên nhánh #6. Ghi base SHA, source tree và ledger riêng cho #7.
- [x] Chạy baseline Ruff/full pytest; ghi skips/dependency state thật. Nếu #13 chưa merge, local embedding vẫn có trên base và không nằm trong cleanup #7. Nếu đã merge, tận dụng SDK/cloud marker/fixture sẵn có.

## File map

| Vùng | Create / Modify |
| --- | --- |
| Điều phối | Create `src/providers/llm/{__init__,contracts,budget,session,factory,adapters}.py`; __init__ không eager-import client |
| Gemini | Create `src/providers/gemini/{__init__,client}.py` |
| Groq/DeepSeek | Create `src/providers/groq/{__init__,client}.py`, `src/providers/deepseek/model.py`; chỉ sửa parser/transport hiện có khi cần tái sử dụng và giữ public compatibility |
| Integration | Modify `src/agent/service.py`, `src/answering/service.py`, `src/agent/runner.py` prompt/opaque metadata handling tối thiểu, `src/answering/system_prompt.md`, `src/api/{agent,answers}.py` wording/error mapping cần thiết |
| Config/docs | Modify `pyproject.toml`, `uv.lock`, `.env.example`, `compose.yaml`, `README.md`; không sửa embedding/runtime/main warmup của #6 chỉ để làm #7 |
| Tests | Create `tests/providers/llm/` và provider contract suites; extend service/API/runner/answer tests, cloud opt-in và import tests |
| Evidence | Create `docs/evidence/2026-12-13-ai-issue-7/`, handover; raw logs/credentials ignored riêng |

Tên file mới là đề xuất cấu trúc; file hiện có đã đối chiếu trên staging4fe136d. Nếu upstream thay đổi trước execution, điều chỉnh nhỏ có ledger, không viết implementation song song với code đã merge.

### Task 1: Request-scoped session và budget

**Files:** Create `src/providers/llm/{__init__,contracts,budget,session}.py`; `tests/providers/llm/{conftest,test_budget,test_session}.py`.

**Interfaces:**
- `ProviderName=Literal['gemini','groq','deepseek']`.
- `LlmRequest(kind, messages, tools=(), response_schema=None)` frozen; messages là tuple Message hiện có; kind là rag/agent.
- Protocol có `async def generate(request: LlmRequest, *, timeout_seconds: float)->ModelReply` và `ProviderFactory(name, create)`; create không gửi request/client I/O.
- `LlmBudget(max_seconds=30.0, *, clock=monotonic)` cung cấp `remaining_seconds()->float`, `charge(elapsed_seconds)->None`.
- `RequestLlmSession(factories, *, budget)` cung cấp `complete(request)->ModelReply`; cùng session qua các model calls.
- Typed failures theo spec5; bổ sung `LlmConfigurationError(code)` có code `missing_credentials`/`invalid_provider_config`, không phân loại bằng text exception.
- Test helpers: FakeClock advance thời gian, FakeAsyncProvider ghi request/timeout/outcomes, ProviderFactory spy. Không dùng provider cloud cho Task1.

- [x] Viết tests `test_order_skip_missing_keys_and_fresh_request`, `test_sticky_provider_survives_second_model_call`, `test_only_429_and_5xx_advance_cursor`, `test_cumulative_budget_excludes_tool_gap`, `test_remaining_is_not_reset`, `test_late_result_is_discarded`, `test_clients_close_on_failure`, `test_backup_validation_is_lazy`.
- [x] Pin scenario: Gemini attempt dùng12s rồi429, Groq dùng8s trả kết quả; remaining10s. Giả lập gap tool50s không trừ thêm budget LLM. Lần model call tiếp timeout<=10s, vẫn Groq; request mới bắt đầu Gemini và có30s riêng. Một test riêng giữ runner outer limit, không coi gap50s là Agent happy path thành công.
- [x] Pin HTTP401/403/404, invalid JSON/protocol, timeout/transport/incomplete đều không gọi provider kế tiếp. Khi còn0s thì không gọi thêm. Model-call counts và raw HTTP attempts không bị SDK retries nhân ngầm.
- [x] Theo quyết định lazy validation đã đồng ý: Gemini khỏe không instantiate backup sai; Gemini429 rồi đến backup có key/sai model phải dừng cấu hình, không gọi DeepSeek. Không có factories/key thì typed missing-credentials trước cloud.
- [x] Run `uv run pytest tests/providers/llm/test_budget.py tests/providers/llm/test_session.py -q` trước code; Expected RED missing feature/assertion, lưu log.
- [x] Triển khai policy/budget tối thiểu; synchronous facade chạy async attempts có cancellation. Không dùng background thread tiếp tục request sau deadline, không lưu session toàn cục, không chạy tool trong session.
- [x] Run cùng lệnh đến GREEN; thêm clock/overlap/concurrent-session assertions nếu phát hiện bug. Chạy Ruff/format touched/full suite phù hợp.
- [x] Lưu evidence thực; review độc lập phạm vi Task1, sửa lỗi có test; commit `feat(llm): add request-scoped fallback and shared time budget`.

### Task 2: Gemini4 adapter — JSON/text và tool calling

**Files:** Create `src/providers/gemini/{__init__,client}.py`, `tests/providers/gemini/test_client.py`; Modify `pyproject.toml`, `uv.lock`, `.env.example` cho SDK/model cần thiết.

**Consumes:** Task1 LlmRequest/typed failures. **Produces:** `GeminiLlmProvider(*, api_key, model='gemini-4-hydrogen', thinking_level='medium', client_factory=None)` implement AsyncLlmProvider. Thinking medium và spec/plan v0.4 đã được duyệt; người dùng cho triển khai Task2 sau Task1.

- [x] Viết test SDK request serialization với transport giả: model hydrogen, RAG JSON schema answer/cited_chunk_ids, Agent function declarations đúng tool được cấp; `automatic_function_calling` disabled, SDK attempts1, timeout<=remaining. Không dùng SDK automatic execution.
- [x] Viết parser/history tests: text bỏ thinking parts, function name/arguments/call_id đúng, same-provider opaque parts/signature được giữ; incomplete/malformed/multiple tool calls không tự chạy hoặc mở rộng correction policy. Giữ ModelReply/Message boundary hiện có.
- [x] Viết elapsed-deadline test bằng HTTP local nhỏ giọt có timeout ngắn được inject; chứng minh cancellation, close và không publish kết quả đến muộn, không đợi30s trong unit test. Kiểm import/constructor không tạo cloud request.
- [x] Run `uv run pytest tests/providers/gemini/test_client.py -q` để thấy RED; ghi rõ expected missing adapter hoặc wire contract khác, không coi lỗi test fixture là bằng chứng feature fail.
- [x] Thêm google-genai>=2.34,<3 nếu base chưa có, khóa version thực tế. Triển khai GenerateContent async client trong loop sở hữu; cấu hình thinking_level, không dùng thinking_budget cũ. Runtime không yêu cầu đổi endpoint public.
- [x] Nếu SDK đã khóa không biểu đạt Gemini4 contract, xác minh bằng test rồi nâng riêng SDK trong giới hạn đã duyệt; không đổi model hoặc cài framework mới để che lỗi.
- [x] Run targeted GREEN rồi unit/offline regression; evidence ghi SDK/client serialized contract, chưa gọi cloud. Review và commit `feat(llm): add Gemini Hydrogen text and tool adapter`.

### Task 3: Groq và DeepSeek dự phòng, history portability

**Files:** Create `src/providers/groq/{__init__,client}.py`, `src/providers/deepseek/model.py`, `tests/providers/groq/test_client.py`, `tests/providers/deepseek/test_model.py`, `tests/providers/llm/test_history.py`. Modify `src/agent/groq_model.py` hoặc `src/providers/deepseek/{client,transport}.py` chỉ khi cần chia sẻ parser thuần/structured HTTP status; giữ class public cũ.

**Produces:** `GroqLlmProvider(*, api_key, model, transport=None)`, `DeepSeekLlmProvider(*, api_key, model='deepseek-flash', transport=None)` implement generate(request,timeout_seconds). Transport mới dùng async HTTPX; legacy constructors/injected clients còn chạy theo contract cũ.

- [ ] Tests Groq Agent Responses và Groq RAG Chat Completions JSON; DeepSeek Chat Completions có JSON mode hoặc tool mode tách biệt. Test HTTP429/5xx giữ status typed trước khi sanitization, invalid2xx không biến thành retryable.
- [ ] Tests codec: cùng Groq giữ reasoning/native order cần thiết; khác provider chỉ dùng canonical messages/tool_calls/tool results, không gửi Gemini signatures/raw parts. Bảo toàn call_id, tool name/args và original tool outputs; không gọi tool để tái tạo history.
- [ ] Test chain Gemini có tool result rồi429→Groq tiếp tục, Groq5xx→DeepSeek tiếp tục; replies chuẩn hóa cùng ModelReply. Scope/labels do runner sở hữu, adapter không tái cấp source IDs.
- [ ] Run `uv run pytest tests/providers/groq tests/providers/deepseek tests/providers/llm/test_history.py -q` RED trước implementation.
- [ ] Implement adapters, reuse parsers thuần khi tương thích. Giữ max_output RAG2048/Agent4096. Không bật builtin provider tools hoặc reasoning feature mới cần history khác ngoài spec; DeepSeek dùng non-thinking cho luồng này theo tài liệu tool calls.
- [ ] Run GREEN và `uv run pytest tests/agent/test_groq_model.py tests/answering/test_provider.py -q`; Expected legacy adapter contracts còn đạt. Không sửa model-name literals trong frozen fixtures để ép pass.
- [ ] Checks/evidence/review trước commit `feat(llm): add compatible Groq and DeepSeek fallback adapters`.

### Task 4: Nối hai service, Markdown/ngôn ngữ và lỗi đúng nghĩa

**Files:** Create `src/providers/llm/{factory,adapters}.py`; Modify `src/agent/service.py`, `src/answering/service.py`, `src/agent/runner.py`, `src/answering/system_prompt.md`, `src/api/{agent,answers}.py`; tests service/API/runner/answer và `tests/providers/llm/test_factory.py`.

**Interfaces:**
- `create_llm_session(*, clock=monotonic, providers=None)->RequestLlmSession` từ env, session mới mỗi request; không có network khi import.
- `SessionModel(session).complete(messages, *, tools=None, tool=None)->ModelReply` cho run hiện có.
- `SessionAnswerClient(session).complete(prompt: GroundedPrompt)->dict[str,object]` serialize JSON/text adapter rồi parse vào answer contract; không tự chạy retrieval.
- Factory giữ key/model names và precedence Board provider PR#5. Nếu cần validation provider đầu để giữ503 trước run thì chỉ validate first selected; backup vẫn lazy. Invalid backup giữa run giữ đường lỗi typed/controlled hiện có, không thêm endpoint/status/DTO.

- [ ] Viết regression test hai default services dùng Gemini, vẫn injectable model/client/retriever/provider như cũ. Không có evidence vẫn refusal/no model call kể cả không có keys. Tất cả key trống -> configuration503 khi cần LLM; không ghi key/SDK payload vào lỗi/log.
- [ ] Viết Agent test docs/cards source labels giữ qua ít nhất2 lần model call và một failover, tool cùng args đã đọc không bị execute lại do fallback. Board A không lẫn Board B, kể cả nhiều request đồng thời.
- [ ] Viết tests JSON invalid vẫn AnswerProviderError/validation/refusal theo trường hợp hiện có; provider unavailable khác insufficient_evidence. Agent retains model_error/model_timeout/model_incomplete; RAG provider fail giữHTTP502, missingcredentials503.
- [ ] Viết Markdown+language tests prompt/controlled-output: bullets/bold/table vẫn qua reference parser, `[S1]`/`[C1]` không bị rewrite, Markdown link label giả/UUID/unknown sources không được chấp nhận. Không snapshot toàn câu model hay thêm UI renderer.
- [ ] Run `uv run pytest tests/providers/llm/test_factory.py tests/agent/test_service.py tests/agent/test_runner.py tests/agent/test_multi_tool_runner.py tests/answering/test_answer.py tests/api/test_answer.py tests/api/test_agent.py -q` RED cho các expectation mới.
- [ ] Nối factory/session sau evidence retrieval cho RAG, một session quanh cả run cho Agent; preserve5/3/1/40s và registry. Sửa plain-text instruction đang mâu thuẫn Markdown nhưng giữ security/reference rules. Không thay prompt thành quy tắc nghiệp vụ top5/hạn3ngày mới.
- [ ] Run targeted GREEN, `uv run pytest tests/api tests/agent tests/answering tests/providers -q`, Ruff/format và full regression. User-generated content/HTML không được tự biến thành code hoặc tool mới.
- [ ] Review trước commit `feat(llm): switch RAG and Agent to request-scoped Gemini fallback`.

### Task 5: Smoke thật, hồ sơ và bàn giao

**Files:** Create `tests/providers/llm/test_cloud_smoke.py`, `tests/structure/test_llm_imports.py`, `docs/evidence/2026-12-13-ai-issue-7/{README.md,results.md,environment.json}`, handover; Modify `.env.example`, `compose.yaml`, README/testing docs/pytest cloud marker nếu cần. Không thay schema/embedding hoặc tạo corpus WS5.

- [ ] Test trước: configured key không tự bật paid smoke; import/health không khởi tạo LLM SDK/client. Cloud test yêu cầu explicit `RUN_CLOUD_TESTS=1`; tái sử dụng marker/guard của #6 nếu đã merge, tránh guard trùng.
- [ ] Smoke GenerateContent thật với model hydrogen: RAG từ source fixture tổng hợp có chunk IDs thật của fixture và pipeline validation thật; Agent tool→answer với Board/provider fixture read-only và runner/labels thật. Ghi model requested/returned, SDK, thinking profile, deadline, command/exit/pass/fail/skip; không khẳng định Backend/DB thật khi tool fixture là fake.
- [ ] Thiếu key/quota/model/SDK hỗ trợ: ghi BLOCKED/SKIP thực, không tự đổi model. Các chain429/5xx, malformedJSON, no-key và budget đã được fake transport chứng minh. Chỉ smoke Groq/DeepSeek thật khi key có và được bật riêng; không gây outage/rate-limit để test.
- [ ] Khi #13 đã merge và có môi trường riêng, bổ sung retrieval+generation với DBPrisma/Tika thật bằng reuse fixture; nếu chưa thì ghi integration pending, không làm provider #7 phụ thuộc trái issue vào code #6 chưa merge.
- [ ] Add env Gemini key/chat model; preserveGroq/DeepSeek settings/Board provider precedence. Compose truyền env LLM cần thiết, không lấy toàn cấu trúc DB/bootstrap cleanup của #6 khi base chưa có.
- [ ] Handover Backend/Frontend60s và mapping unavailable vsinsufficient-evidence; đây chỉ là tài liệu, không chạm repo khác. Giới hạn external runner/tool walltime không được quảng cáo là SLA vìLLM30s chỉ là phần model.
- [ ] Run `uv run ruff check .`, `uv run ruff format --check <all-existing-python-files-in-PR-diff>`, `uv lock --check`, `uv run pytest`, `uvx pip-audit --path .venv/Lib/site-packages --format json --output <evidence>`, `git diff --check`. Expected exit0 cho lint/format/tests/lock/diff; audit ghi kết quả thật và phân loại baseline, không ép upgrade ngoài scope.
- [ ] Review độc lập toàn diff từ base staging đến candidate cuối và evidence; sửa lỗi quan trọng bằng RED→GREEN, rerun checks bị ảnh hưởng. Verify cùng source content/SHA trước bàn giao. Ghi rõ chưa test nếu sandbox/network chặn.
- [ ] Commit `test(llm): verify Hydrogen fallback and document integration evidence`; giữ worktree và private files. Chỉ dừng ở local commit, chờ user cho phép push/PR vào staging riêng cho #7.

## Tiêu chí hoàn thành từng phần

Một phần chỉ complete khi tests dự kiến thực sự có/chạy/đạt, evidence và review được đọc, các exception/rulings được ghi, commit local rõ phạm vi. Không dùng số test cũ của #6 thay cho lần chạy #7. Không nâng status draft thành approved dựa trên việc đọc tài liệu.

Mỗi commit lưu command/exit/pass/fail/skip và base/head trong ledger; raw logs ignored nhưng giữ để đối chiếu. Không commit `.env`, database URLs, keys, source files thật hoặc native model/provider payloads.

## Self-review của plan dự thảo

- Spec1–3 → scope và Global Constraints, không đưa các yêu cầu Board mới vào Task4.
- Spec4.1/5 → Task2/3, wire/native history/interfaces thống nhất; ModelReply/Message của runner là boundary dùng chung.
- Spec4.2 → Task1, Task2 elapsed cancellation và Task4 session quanh toàn run; ReviewFocus1 có test chia sẻ budget và slow drip.
- Spec4.3 → Task4, giữ DTO/error/refusal/citation; ReviewFocus4/5 có tests format/Markdown/source scope.
- Spec6 → prep+Task2 SDK+Task4 factory+Task5 env/handover; ReviewFocus3 có regression lazy backup validation.
- Spec7 → Task5 evidence/cloud opt-in và final gates. Doc verification không được ghi thành live smoke đã PASS.
- Builder check của spec đã nêu một lựa chọn quan trọng: validation timing backup sai cấu hình; người dùng đã đồng ý lazy validation và Task1/4 pin tests tương ứng. Không coi tests dự kiến là việc đã làm hoặc tài liệu đã được duyệt toàn bộ.
- Thinking medium, one-attempt policy và lazy validation backup đã được người dùng đồng ý qua grill-me. Cả hai tài liệu v0.4 đã được người dùng duyệt; hiện chỉ Task1 được bắt đầu, Task2–5 chưa làm.
