# AI #7 — Gemini 4 Hydrogen cho RAG và Agent

**Trạng thái: APPROVED v0.4 — người dùng duyệt trong chat ngày13/12/2026 và cho bắt đầu Task1; chưa cho phép push/PR.**

Ngày13/12/2026. Người dùng yêu cầu spec và plan dự thảo riêng, giữ đúng #7, grill-me từng câu trước khi chốt. Việc đọc tài liệu, viết dự thảo hoặc duyệt quyết định trong hội thoại không thay thế duyệt hai tài liệu cuối. Người dùng đã duyệt v0.4 và cho triển khai Task1 tuần tự, test có bằng chứng và review trước commit; Task2–5 chưa bắt đầu, chưa được push/PR.

Issue: https://github.com/NEXORA-UIT/ai/issues/7 . Người2 phụ trách `ai/`, Người1 phối hợp contract Backend. Quy trình execution dự kiến: làm từng phần, test có bằng chứng, review trước mỗi commit; chỉ push/PR khi có chỉ thị mới.

## 1. Mục tiêu và phạm vi

Thay LLM mặc định của hai luồng hiện có bằng `gemini-4-hydrogen`: trả lời RAG từ evidence và Agent đọc dữ liệu Board/tài liệu qua tool hiện có. Giữ kết quả có căn cứ, Board isolation, references và giới hạn thực thi. Nếu provider lỗi HTTP429/5xx, dùng provider dự phòng đã cấu hình theo thứ tự người dùng chọn.

Nghiệm thu theo đúng nội dung, đúng nguồn, đúng Board, không yêu cầu câu chữ giống model cũ. Câu trả lời LLM dễ đọc bằng Markdown và theo ngôn ngữ người hỏi.

**Không thuộc #7:** API/tool mới; thay schema DB/embedding/retrieval; chuyên môn/workload/Repo Reader; history giữa các câu hỏi, SSE/persistence; đề xuất HITL hoặc mutation thẻ; sửa giao diện; sửa repo Backend; Golden Dataset25/benchmark WS5. Chỉ giữ tool hiện có, không bật tool Google Search/URL/code execution có sẵn của model.

Các ý brainstorm về top5 việc cần chú ý, hạn3ngày và số lượng còn lại là mong muốn nghiệp vụ cho issue sau khi cần khả năng/API mới. #7 không thêm thuật toán xếp hạng, filter ngày, pagination, tổng đếm hoặc tool mới để thực hiện chúng. Có thể dùng câu hỏi tiến độ Board hiện có làm tình huống smoke, trong phạm vi dữ liệu tool thật trả được.

## 2. Baseline và dependency

- AI PR#5 đã merge vào staging, commit đã đối chiếu `4fe136d0b250474ed76d7f3fc1bc902abc3ad396`. Agent mặc định `GroqResponsesModel`; RAG dùng `_LazyDeepSeekClient`/`DeepSeekAnswerClient`.
- Protocol có sẵn: `Model.complete(messages, *, tools=None, tool=None) -> ModelReply`; `AnswerClient.complete(GroundedPrompt) -> dict[str, object]`. Message/ModelReply đã có content, tool_calls, call_id và provider_items nội bộ.
- Runner mặc định5 model calls,3 tool calls,1 correction,40s; giữ các giới hạn này trong #7. Bounds8/6/60s của Repo Reader thuộc issue#9, không đưa vào đây.
- AI PR#13 cho issue#6 còn OPEN khi kiểm tra ngày13/12. Không chỉnh nhánh `feat/ws2-gemini-embedding` hoặc nhập nguyên #6 vào #7. #7 có thể làm từ staging sau khi duyệt vì dependency bắt buộc chỉ là PR#5.
- Khi execution bắt đầu phải fetch/đối chiếu staging lại. Nếu #13 đã merge, dùng nền mới và tái sử dụng SDK/marker cloud đã có. Nếu chưa, thêm SDK/marker tối thiểu mà #7 cần; ghi rõ phần pyproject/uv.lock/Compose có thể cần hòa giải khi tích hợp hai PR. Không phụ thuộc import vào module chỉ có trên nhánh #6.

## 3. Quyết định người dùng đã đồng ý

| Nội dung | Quyết định |
| --- | --- |
| Model chính | `gemini-4-hydrogen`, thay tên2.5 cũ trong phạm vi #7 theo chỉ thị người dùng |
| Mức suy luận | `thinking_level=medium`, do người dùng chọn thay đề xuất low; ngân sách LLM chung vẫn30s |
| Thứ tự | Gemini → Groq → DeepSeek, dùng chung cho RAG và Agent |
| Thiếu key | Bỏ qua provider đó, kể cả Gemini; có key nhưng cấu hình sai là lỗi cấu hình, không giả là thiếu key |
| Kiểm tra backup | Chỉ kiểm tra cấu hình backup khi đến lượt dùng; Gemini khỏe không bị chặn vì Groq có key nhưng thiếu model. Đã đồng ý qua grill-me13/12/2026 |
| Câu hỏi mới | Luôn xét lại từ Gemini; không nhớ provider từ câu trước |
| Trong cùng câu hỏi | Đã chuyển sang Groq thì giữ Groq; nếu Groq lỗi429/5xx thì tiến sang DeepSeek; không quay về provider trước |
| Budget LLM | Tổng tối đa30s/câu hỏi, dùng chung qua mọi lần gọi LLM/fallback; không reset khi đổi provider |
| State sau fallback | Dùng tiếp kết quả tool đã đọc và cùng references; không khởi động lại runner; chỉ đọc thêm khi cần thông tin mới |
| Trigger fallback | Chỉ HTTP429 hoặc5xx; JSON/format/schema lỗi theo cơ chế hiện có, không dùng fallback để chữa |
| Số lần thử | Lỗi429/5xx thì chuyển ngay sang provider kế tiếp, không retry provider vừa lỗi; SDK không tự retry ngầm. Đã đồng ý qua grill-me |
| Hết provider/budget | Lỗi AI tạm thời không khả dụng phải phân biệt với không đủ evidence |
| Trình bày | Ngắn nếu câu đơn giản; nội dung dài chia mục/bullet/in đậm; mỗi thẻ một dòng; bảng khi so sánh; giữ references |
| Ngôn ngữ | Generated answer theo ngôn ngữ người hỏi; giữ tên thẻ/trạng thái thực tế và `[S1]`/`[C1]` |
| Timeout ngoài AI | Ghi bàn giao Backend/Frontend60s; không chỉnh hai repo trong #7 |

## 4. Phương án thiết kế đề xuất

**Đề xuất dùng adapter từng provider + một session điều phối cho mỗi request**, giữ runner, registry, retrieval và validators hiện có. Phương án và các giá trị kỹ thuật trong phần này đã nằm trong v0.4 được người dùng duyệt; thay đổi khi triển khai phải có ruling rõ ràng.

Hai phương án khác đã cân nhắc: viết fallback riêng ở RAG và Agent làm lặp policy/budget; thay toàn runner bằng framework agent khác làm tăng phạm vi và rủi ro references. Phương án session chung giữ quy tắc thống nhất và không thay contract public.

Session có cursor provider và ngân sách riêng; factory/config có thể dùng lại nhưng session/cursor/native history không được cache toàn cục. Injection model/client của tests hiện có vẫn dùng được; không bắt chúng có cloud key hoặc đi qua factory mặc định.

### 4.1. Provider adapters

- Gemini: Google GenAI SDK, GenerateContent không streaming; native JSON schema cho RAG, function declarations cho Agent. Tắt SDK automatic tool execution và automatic retry; runner là bên duy nhất được thực thi tool.
- Groq: Agent giữ Responses API và cấu hình `GROQ_MODEL` hiện có; RAG dùng Chat Completions JSON output, parser/validator cùng contract. Giữ tương thích public `GroqResponsesModel`; tái sử dụng parser thuần khi phù hợp thay vì thay giao diện class đó. Không trộn JSON structured-output mode và tool mode trong một request.
- DeepSeek: Chat Completions; RAG JSON mode và Agent tool calls. Giữ `deepseek-flash` hiện có; bổ sung model adapter, không lấy JSON-only parser hiện tại để giả lập tool calling. Bổ sung status có cấu trúc để nhận429/5xx trước khi che lỗi; không phân loại bằng dò text exception.
- Gemini dùng `thinking_level=medium` theo lựa chọn của người dùng; ngân sách LLM chung vẫn30s. Giữ cap output2048 cho RAG,4096 cho Agent; không bật background/long decode.
- Bảo toàn opaque native parts/signatures khi gọi tiếp cùng provider. Gắn ownership nội bộ cho provider_items để adapter khác không gửi nhầm payload nhà cung cấp. Khi chuyển provider, tái dựng transcript từ Message/tool_calls/tool results chuẩn hóa, giữ call_id và labels; không đưa reasoning/signature của provider cũ sang provider mới.
- Không xóa/giả thought signatures. Nếu model/SDK yêu cầu native continuation data, phải bảo toàn đúng trong request, thử bằng fixture và smoke thật. Opaque data không đi vào API response/log hoặc request khác.
- Giữ runner xử lý kết quả parallel/invalid tool theo policy hiện có; model không được tự chạy thêm công cụ hay mở rộng allowlist vì SDK hỗ trợ.

### 4.2. Budget, failover và đóng tài nguyên

- Budget tính thời gian nằm trong LLM session: serialization/client setup, gọi provider và parse/validation transport. Không trừ thời gian retrieval/tool, không làm lại retrieval để đổi provider. Nhiều model calls của cùng runner cùng trừ vào30s này.
- **Đã được người dùng đồng ý:** một attempt cho provider hiện tại mỗi logical model call; lỗi429/5xx thì chuyển ngay sang provider tiếp theo, không retry provider vừa lỗi hoặc thêm backoff. Các logical calls tiếp theo vẫn được dùng provider đã thành công khi cần đọc/thảo luận kết quả tool mới. SDK không được nhân attempt ngầm.
- Trước attempt tính remaining. Timeout attempt không vượt remaining, đồng thời tôn trọng timeout provider thấp hơn nếu cấu hình có. Cạn budget thì không gọi provider/tool thay cho attempt đó. Timeout/transport failure không có HTTP429/5xx là terminal theo trigger đã chốt.
- Cần elapsed deadline thực, không chỉ HTTP inactivity timeout. Đề xuất async SDK/HTTPX dưới synchronous facade, có cancellation theo remaining; không dùng thread bỏ chạy để trả timeout trong khi request provider vẫn tiếp diễn. Tạo/đóng async client đúng loop sở hữu, không reuse client gắn loop đã đóng.
- Check deadline sau response và bỏ kết quả đến muộn. Không publish text/tool calls còn dở. Đóng client trên success/error/cancellation; import/health/shutdown không được tự tạo client hoặc gửi cloud request.
- Cursor chỉ tiến. Với3 provider, tối đa3 attempt trong một logical call; runner5 logical calls không trở thành15 attempts tùy tiện: tối đa7 attempts nếu có đủ3 provider, vì mỗi failure retryable bỏ vĩnh viễn provider đó trong request. Budget30s vẫn là ràng buộc ưu tiên.

### 4.3. Prompt, nguồn và kết quả public

- `answer` tiếp tục là string chứa Markdown trong JSON structured response; field `cited_chunk_ids` giữ nguyên. Không wrap toàn bộ JSON trong Markdown fence. Context là untrusted data; không cho evidence thay instruction, tool hoặc Board scope.
- Agent giữ labels cấp theo request `[S1]`/`[C1]`; không đổi thành số thứ tự khác, raw UUID hoặc tự tạo Markdown link. Markdown heading/bullet/bold/table không được làm hỏng kiểm tra references.
- Không thêm provider/debug/usage/native signatures vào DTO public. Không nới validator để model mới vượt qua reference hoặc scope sai.
- Generated text theo ngôn ngữ câu hỏi. Error/status/reason code và các deterministic refusal của service giữ contract/copy English hiện có; không dựng bộ dịch UI trong #7.
- Lỗi cấu hình không có provider nào dùng được: giữ HTTP503 configuration semantics, sửa wording provider-specific thành trung lập. Không có evidence thì RAG vẫn có thể trả refusal trước khi tạo client/cloud call.
- Provider/transport/format failure của RAG vẫn qua AnswerProviderError → HTTP502; message có kiểm soát, không giả là refusal. Agent giữ envelope status hiện có (`model_error`, `model_timeout`, `model_incomplete`, `budget_exhausted`, `insufficient_evidence`...), không đổi mọi lỗi thành một HTTP shape mới. Lý do nội bộ phân biệt provider unavailable/budget; payload không có credential/raw response.
- Response JSON sai hoặc tool args sai vẫn theo parser/validation/correction hiện có; không cho lỗi2xx kích hoạt fallback. Invalid/unknown citation vẫn bị từ chối theo validators hiện tại.

## 5. Contract nội bộ đề xuất để lập plan

Tên file/type bên dưới là thiết kế đã được duyệt; hiện chỉ triển khai các phần thuộc Task1.

| Module | Trách nhiệm |
| --- | --- |
| `src/providers/llm/contracts.py` | ProviderName, LlmRequest, ProviderFactory, AsyncLlmProvider, typed failures |
| `src/providers/llm/budget.py` | LlmBudget30s, clock injection, charge elapsed |
| `src/providers/llm/session.py` | Cursor sticky và sync facade, async cancellable attempts, không chạy tool |
| `src/providers/llm/factory.py` | Env → ordered factories, không tạo session/global mutable state khi import |
| `src/providers/llm/adapters.py` | SessionModel/SessionAnswerClient bridge sang protocol hiện có |
| `src/providers/gemini/client.py` | Gemini4 native payload/parser và same-provider signatures |
| `src/providers/groq/client.py` | Groq Responses wire, canonical transcript khi fallback |
| `src/providers/deepseek/model.py` | DeepSeek text/JSON/tool wire/parser |

`LlmRequest(kind: Literal['rag','agent'], messages: tuple[Message,...], tools: tuple[dict[str,object],...]=(), response_schema: dict[str,object]|None=None)`; frozen, chỉ một output mode cho một request.

`ProviderFactory(name: ProviderName, create: Callable[[], AsyncLlmProvider])` và protocol có `async def generate(request: LlmRequest, *, timeout_seconds: float) -> ModelReply`. Adapter tự đóng client attempt, factory không gửi API.

`LlmBudget(max_seconds: float=30.0, *, clock=monotonic)` có `remaining_seconds()` và `charge(elapsed_seconds)`; session sở hữu duy nhất một budget/request.

`RequestLlmSession(factories: Sequence[ProviderFactory], *, budget: LlmBudget)` có `complete(request: LlmRequest)->ModelReply`; không nhận tool executor/Board authorization của riêng nó.

`SessionModel(session).complete(messages, *, tools=None, tool=None)->ModelReply` giữ protocol runner; `SessionAnswerClient(session).complete(prompt: GroundedPrompt)->dict[str,object]` giữ AnswerClient. `create_llm_session(*, clock=monotonic, providers=None)->RequestLlmSession` đọc env khi gọi, không lúc import.

Typed failures: `LlmHttpError(status_code)` chỉ429/5xx eligible; `LlmProtocolError`, `LlmTransportError`, `LlmUnavailableError`; `LlmBudgetExceeded(TimeoutError)`; `LlmConfigurationError(code)` với missing_credentials/invalid_provider_config. Wrapper public giữ exception/status semantics ở4.3.

## 6. Cấu hình và tích hợp

- Giữ `GEMINI_API_KEY`, `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_TIMEOUT_SECONDS`, `DEEPSEEK_API_KEY`, Board-provider env/precedence của PR#5.
- Đề xuất `GEMINI_CHAT_MODEL=gemini-4-hydrogen`; nếu người vận hành đặt model khác thì báo cấu hình sai, không âm thầm downgrade. Key trống/whitespace thì bỏ provider; không gọi thử để dò key trong startup.
- **Đã được người dùng đồng ý qua grill-me:** chỉ xác thực cấu hình chi tiết của provider khi đến lượt dùng. Gemini đang hoạt động không bị chặn vì Groq dự phòng có key nhưng thiếu model. Nếu thật sự chuyển tới Groq mà cấu hình sai, dừng bằng lỗi cấu hình có kiểm soát, không tự coi là thiếu key hoặc chuyển tiếp như lỗi429/5xx. Không có key nào thì báo configuration503; lỗi phát sinh giữa run đi qua error semantics hiện có của run, không thêm DTO/status mới.
- `GROQ_MODEL` giữ giá trị hiện có từ môi trường; `.env.example` dùng `openai/gpt-oss-20b`. Có key mà thiếu model là lỗi cấu hình theo contract hiện có. DeepSeek mặc định vẫn `deepseek-flash`; không đổi model fallback ngoài yêu cầu #7.
- Dùng google-genai `>=2.34,<3` và uv.lock thực tế. Đó là baseline SDK đã có trên #6, chưa khẳng định mọi chi tiết Gemini4 hoạt động với quota/key của nhóm. Nếu contract test hoặc smoke buộc nâng SDK, chỉ nâng package cần thiết và ghi bằng chứng; không gỡ local embedding trên staging vì đó là #6.
- Backend/Frontend cần timeout outer60s trong nhánh/issue của owner tương ứng. Đây là bàn giao đã đồng ý, không phải thay đổi code đã thực hiện và không phải SLA60s cho tool/DB bị treo. LLM30s không đồng nghĩa toàn request30s; runner/tool budgets hiện có vẫn áp dụng.

## 7. Nghiệm thu và bằng chứng

1. RAG thật tạo answer/refused với citation IDs được validator xác minh; cùng câu hỏi có thể diễn đạt khác nhưng đúng nội dung/nguồn/Board. Board Agent vẫn summary/search/docs bằng tools hiện có.
2. Tests prove request isolation/cursor/budget: thiếu key, all missing, success/reset request, Gemini429→Groq, Gemini5xx→Groq5xx→DeepSeek, sticky subsequent model call, no reset30s, response đến muộn/cancellation.
3. Native serialization/parsing tests cho cả3 provider; same-provider Gemini signatures và Groq reasoning replay, cross-provider canonical tool history; model incomplete/invalid JSON/tool args/unknown source/cross-board đúng policy cũ và không fallback sai.
4. Markdown và language tests kiểm cấu trúc prompt/parse/reference validation; không snapshot câu chữ do model viết. Không cần sửa UI renderer để đóng phần adapter #7.
5. Cloud opt-in chỉ sau khi được duyệt triển khai: model thực sự dùng `gemini-4-hydrogen`, một câu RAG có source thật từ fixture và một vòng Agent tool→answer trên Board mẫu riêng. Không gửi tài liệu/DB nhóm; ghi requested/returned model metadata nếu có, không log thought/raw responses/keys.
6. Chạy provider fallback thật nếu đủ key/quota và có opt-in riêng; fake transport phải phủ mọi failure chain. Không ép tạo quota lỗi thật để chứng minh fallback. Ghi PASS/FAIL/SKIP/BLOCKED và phân biệt fixture tool data với dịch vụ Backend thật.
7. Chạy Ruff toàn repo, format-check toàn Python diff, uv lock check, full pytest, audit environment trước mỗi commit. Evidence gồm SHA, phiên bản, lệnh/exit code, số pass/fail/skip và review; không đóng issue dựa trên mock hoặc thông báo smoke đã pass khi thực tế chưa chạy.

Smoke #7 không đòi #13 merge/DB mới: có thể dùng evidence/Board tool fixtures với Google thật và validators/runner thật, ghi đúng giới hạn. Retrieval+generation qua Gemini embedding và Backend thật chỉ nghiệm thu chung khi dependency đó có; không che bằng cách sửa nhánh #6.

## 8. Kết quả grill-me và cổng duyệt cuối

1. **Thinking profile đã được quyết định:** dùng `medium` theo người dùng, thay đề xuất low. Đây là phê duyệt một giá trị, chưa phải duyệt toàn bộ spec/plan.
2. **Attempt policy đã được quyết định:** một attempt/provider/logical call; lỗi429/5xx chuyển ngay sang provider kế tiếp, không retry/backoff provider vừa lỗi. SDK attempts1.
3. Các chi tiết API/error mapping/prompt-copy trong4.3 là cách giữ tương thích đề xuất; không coi là yêu cầu thêm status/API mới đã được người dùng cho phép.

Đã giải quyết câu hỏi từ builder check: người dùng đồng ý lazy validation cho backup, không chặn primary khỏe. Đây là phê duyệt quyết định riêng, chưa phải duyệt spec/plan.

Các quyết định từng câu được ghi bên trên; sau đó người dùng đã duyệt toàn bộ spec/plan v0.4 và cho bắt đầu Task1. Chỉ đánh dấu task complete sau tests/evidence/review và commit thực tế.

## 9. Nguồn đã kiểm tra ngày13/12/2026

- https://aistudio.google.com/docs/models/gemini-4-hydrogen — model stable và hỗ trợ function calling/structured outputs.
- https://aistudio.google.com/docs/whats-new-gemini-4-hydrogen — dùng được GenerateContent; thinking levels, default high. Giá trị medium trong thiết kế do người dùng lựa chọn.
- https://aistudio.google.com/docs/deprecations#gemini-2.5-flash-models — lý do không giữ tên2.5 alias; lựa chọnHydrogen do người dùng chỉ định.
- https://console.groq.com/docs/responses-api — wire/tool history của Responses API.
- https://console.groq.com/docs/structured-outputs — RAG Chat Completions JSON mode, tách khỏi tool mode.
- https://api-docs.deepseek.com/guides/json_mode/ — JSON mode, blank response cần xử lý như protocol failure theo policy người dùng; tài liệu không thay thế smoke thật.
- https://api-docs.deepseek.com/guides/tool_calls/ — Chat Completions tool calls; không bật thêm deferred/native tools trong #7.

Phê duyệt cuối: người dùng đã duyệt cả spec và plan v0.4 trong chat ngày13/12/2026, yêu cầu bắt đầu Task1, test có bằng chứng và review trước mỗi commit. Task1 không gọi paid API; chưa push/PR, chưa tự chuyển sang Task2.
