# Sai lầm & bài học

Ghi lại những **quyết định kỹ thuật sai** và những **lần xử lý sai** trong dự án — không phải
danh sách bug. Bug là hệ quả; file này ghi cái lựa chọn/cách làm đã sinh ra bug, để không
chọn sai lần hai.

`docs/decisions/` ghi *đã chọn gì và vì sao*. File này ghi *chọn thế là sai ở đâu*.

## Luật ghi

- Một mục = một quyết định hoặc một cách xử lý, trả lời 5 câu:
  **Đã quyết/đã làm gì** · **Sai ở đâu** · **Cái giá** · **Bài học** · **Giờ làm thế nào**.
- Chỉ ghi khi thấy được *lựa chọn* sai, không ghi lỗi gõ nhầm hay bug một dòng.
- Ghi ngay trong lượt phát hiện ra, cùng commit với bản sửa. Mới nhất lên trên.
- Không sửa mục cũ; hiểu sai thì thêm mục mới trỏ về mục cũ.
- Quyết định sai của Claude (đoán thay vì đo, báo "đã verify" khi chưa, sửa triệu chứng
  thay vì gốc) cũng ghi ở đây.

---

## Chọn công nghệ / kiến trúc

### Khối "đã xác minh": định dạng trích dẫn cố sửa bằng prompt, và khối dựng từ truy vấn đã viết lại (2026-11-16)
- **Đã quyết:** (a) model chép nguyên tiêu đề khối vào ngoặc (`[Bảng đã xác minh (nguồn: 293/2025/NĐ-CP, …)]`) →
  `_cited_sources` không thấy `[N]` nên `sources=[]`; sửa bằng cách siết chỉ dẫn trong `_ANSWER_MODE_BLOCKS`. (b) Khối bảng/phép
  tính dựng bên trong `generate_answer` từ tham số `query` — chính là truy vấn của state, đã có thể bị node reformulate ghi
  đè sau khi grader chấm "không đủ".
- **Sai ở đâu:** (a) temperature 0, hai lần siết prompt (thêm câu "chỉ dùng [N]" rồi bỏ ví dụ phản diện) đều không đổi hành
  vi — model vẫn chép tiêu đề khối; đây là dạng trả lời không kiểm soát được bằng lời, thuộc về code. (b) Reformulate viết
  lại câu cho truy hồi và làm rơi dữ kiện: "đã đóng BHTN 5 năm" → "Cách tính tiền trợ cấp … khi chấm dứt hợp đồng đúng
  pháp luật"; bước trích dữ kiện nhận câu đó, trả về thiếu `thang_dong_bhtn`.
- **Cái giá:** (a) câu trả lời đúng số 4.730.000 đồng nhưng UI không có thẻ nguồn nào — người dùng không bấm được vào căn cứ;
  (b) cùng câu hỏi, lượt có reformulate trả lời "chưa cung cấp số tháng BHTN" và bày ra hai "trường hợp" thay vì 30.000.000
  đồng — sai vì mất dữ kiện người dùng đã nêu, dễ bị đọc thành "hệ thống không tính được". Đo lại sau sửa: 30.000.000 đồng,
  p50 4.5 s.
- **Bài học:** (a) định dạng của thứ máy đọc (`[N]` đi vào `sources`) phải do code bảo đảm, prompt chỉ nên mô tả nội dung;
  (b) khối "đã xác minh" là chứng từ về CÂU HỎI CỦA NGƯỜI DÙNG, nên mọi bước trích dữ kiện phải chạy trên câu gốc — truy vấn
  truy hồi là biến thể do hệ thống viết, không thay thế được.
- **Giờ làm thế nào:** `generator._rewrite_verified_brackets`/`_rewrite_verified_stream` (ngoặc chứa số hiệu đoạn đã truy hồi
  → `[N]`, không khớp thì bỏ ngoặc giữ chữ), thẻ nguồn `verified` tất định nối sau `_cited_sources` (index âm, khử trùng theo
  số hiệu) cho mọi đường (REST, `answer_node_async`, WS qua contextvar), UI gắn nhãn "Số liệu đã xác minh";
  `generate_answer`/`stream_answer` nhận `block_query`, graph truyền `original_query`.

### Cue intent `calculate`/`table_lookup` dựa trên dấu hiệu hình thức, chưa đo trên gold trước khi nối vào prompt (2026-11-16)
- **Đã quyết:** `cue_intent` gắn nhãn `calculate` khi câu hỏi CÓ CHỮ SỐ (+ regex tên khoản trợ cấp), và `table_lookup` khi
  câu hỏi chứa "tuổi nghỉ hưu" (hoặc "nghỉ hưu" + giới + năm). Nhãn này chèn khối "Phép tính/Bảng đã xác minh" kèm chỉ dẫn
  BẮT BUỘC vào prompt, và `calculate` tốn thêm một lời gọi LLM trích dữ kiện.
- **Sai ở đâu:** cả hai dấu hiệu đều không phải là "câu hỏi cần tính / cần tra một ô". Chữ số xuất hiện trong hầu hết câu
  hỏi luật (số năm đóng, %, năm hiệu lực). "Tuổi nghỉ hưu" xuất hiện trong câu hỏi về trợ cấp hằng tháng, về điều kiện
  hưởng lương hưu, về nghỉ hưu sớm/muộn. Đo trên gold sau khi đã nối xong: `calculate` bắt **16 câu** (legal_qa_200 +
  multihop + graphrag), chỉ **1** là bài tính thật (`lh_m01`); 13 câu còn lại là hỏi thời hạn/điều kiện/danh mục chế độ.
  `table_lookup` bắt 24 câu, **2 câu nhận số SAI** (`lh_t01` nghỉ hưu sớm do nặng nhọc, `mh_20` tuổi cao hơn cho chuyên
  môn cao — bảng chỉ có dòng điều kiện bình thường), 9 câu chèn tuổi hưu vào câu không hỏi tuổi.
- **Cái giá:** nếu không đo, mỗi câu sai nhận một khối số liệu "đã xác minh" trả lời một câu KHÁC — đúng loại lỗi "câu trả
  lời sai có thẩm quyền" mà corpus/registry sinh ra để chặn; cộng thêm 13 lời gọi LLM vô ích mỗi lượt.
- **Bài học:** cue nào dẫn tới khối số liệu bắt buộc/chi phí LLM thì phải đo precision trên toàn bộ gold TRƯỚC khi nối vào
  prompt — cùng chuẩn với một intent mới. Dấu hiệu hình thức (có chữ số, có từ khoá) chỉ là ứng viên; dấu hiệu thật là
  "câu hỏi đang hỏi đúng đại lượng mà khối chứa" (số tiền cụ thể → bài tính; một con số tuổi + năm/giới → ô bảng).
- **Giờ làm thế nào:** `calculator.cue()` thêm cổng SỐ TIỀN (`\d … triệu|đồng|tr`) trước `detect` (detect giữ nguyên — router
  LLM vẫn được gắn nhãn calculate và khối chỉ có công thức + dữ kiện thiếu). `tables.parse_query` chỉ tra tuổi khi câu HỎI
  tuổi (`bao nhiêu tuổi`, `tuổi nào`, `ở/đến tuổi`, hoặc chủ đề "tuổi nghỉ hưu" + năm/giới) và loại hẳn câu nghỉ hưu
  sớm/muộn; năm phải gắn với "nghỉ hưu" (năm của văn bản không tính). Đo lại: calculate 1/1 đúng, table_lookup 20 câu
  toàn câu lương/đúng tuổi (còn `g2_b034` hỏi % nhưng có kèm tuổi — chấp nhận), multihop/graphrag 0 nhãn.

### Phân xử phạm vi bằng regex, và để đường "hết LLM" trả lời mà không qua cổng nào (→ 2026-11-13)
- **Đã quyết:** câu giao tiếp/ngoài phạm vi nhận diện bằng regex (`_CONV_PATTERNS`; bản sửa mục ngay dưới thêm mẫu
  mở "tâm sự", "chia tay", "buồn chán"...); việc từ chối thật nằm ở prompt trả lời (rule 4). Đường WS không gọi
  grader; reranker tắt nên ngưỡng điểm = 0; `_build_extractive_answer` trích top-3 khi LLM sập.
- **Sai ở đâu:** phạm vi là bài toán ngữ nghĩa mở, regex sai cả hai chiều. Đo trên `data/eval/scope_questions.json`
  (55 câu, `reports/scope_eval_scopeset.json`): regex bắt **2/25** câu ngoài phạm vi và chặn nhầm **4/20** câu hỏi
  luật lẫn chuyện riêng ("chia tay xong nghỉ việc có trợ cấp thất nghiệp không", "bị trầm cảm… có hưởng chế độ ốm
  đau không", "tâm sự: công ty nợ lương"). Còn khi LLM sập thì không còn gì phán đoán: mọi lớp chặn đều nằm trong LLM.
- **Cái giá:** "tôi có 1 số vấn đề về tình cảm" → 40 s ở bước diễn giải (timeout 20 s × 3 cặp), rồi 3 biểu mẫu BHTN
  trích nguyên văn như một câu trả lời có thẩm quyền; "hi" mang nhãn "Không tìm thấy trong dữ liệu".
- **Bài học:** regex chỉ cho dạng đóng (PII, số hiệu, `[N]`, lời chào nguyên câu). Phán đoán ngữ nghĩa giao LLM; mọi
  đường trả lời — kể cả đường suy giảm — phải qua một cổng tất định không phụ thuộc LLM.
- **Giờ làm thế nào:** `graph._normalize_query` = một lời gọi trả `{query, scope}` (gộp thêm dấu + diễn giải); regex
  chỉ còn lời chào nguyên câu; `scope` ngoài phạm vi/giao tiếp ⇒ trả lời soạn sẵn, không truy hồi (REST lẫn WS).
  Generator chặn cosine < HOPELESS trước LLM trên mọi đường. Hết mọi LLM thì hệ thống KHÔNG trả lời: báo "không kết nối
  được LLM" (`llm_unavailable`) — bỏ hẳn trích nguyên văn (user quyết 13/11: không LLM thì không có ai đọc đoạn trích).
  LLM trên cùng 55 câu: 54/55, 0 lọt, 0 chặn nhầm (1 `llm_failed` → vẫn đi tra cứu).
  Trên 208 câu gold: 164 câu LLM trả lời được đều đúng nhãn (regex: 0/9 câu ngoài phạm vi); 44 câu `llm_failed`
  thành chuỗi vì 429/503 — cổng LLM chỉ mạnh khi nhà cung cấp còn sống, nên lớp cosine vẫn phải có.

### Đặt timeout 6 s cho lời gọi phân loại theo con số "flash-lite ~0.7 s" thay vì đo (2026-11-13)
- **Đã làm:** Claude đặt `_NORMALIZE_TIMEOUT_S = 6` dựa trên độ trễ ghi trong CLAUDE.md, một model duy nhất.
- **Sai ở đâu:** timeout là lỗi "cả model" ⇒ cooldown 120 s trên mọi key (`generator._error_kind`). Lượt gọi nguội
  của flash-lite đo được 8–10 s ⇒ lượt eval đầu: 2 câu đúng rồi 53 câu `llm_failed` ở 0 s.
- **Cái giá:** một lượt eval bỏ; suýt đọc thành "LLM không phân loại được".
- **Bài học:** timeout trên critical path đặt theo phân phối độ trễ đo được, và phải biết timeout kéo theo cơ chế gì.
- **Giờ làm thế nào:** 12 s + model dự phòng (judge rồi generation models). Đo cùng lượt: p50 2,6 s, p95 7,4 s.

### WebSocket chat endpoint bỏ qua router, ép lời chào và câu giao tiếp vào pipeline RAG 4 bước (2026-11-13)
- **Đã quyết:** Thêm `websocket_stream` để stream token trực tiếp cho UI web mà không đi qua `run_agent` (tránh overhead LangGraph).
- **Sai ở đâu:** `run_agent` (REST) có `router_node` và kiểm tra `_SMALLTALK_RE`, nhưng `websocket_stream` lại đâm thẳng vào `_normalize_query` (Gemini) -> `retrieve_with_context` -> `research` -> `stream_answer`. Mặt khác, router chỉ có regex cụt ngủn cho từ < 12 ký tự, câu như "tôi chưa hỏi về công việc, tôi muốn nói chuyện trước" bị trượt regex, gán thành `simple_qa` (fast-path <= 6 từ) rồi chạy RAG.
- **Cái giá:** Câu "hi" mất 8.1s, câu nói chuyện mất 19.1s. Sau đó bị từ chối bằng khuôn hành chính cứng nhắc: "Tôi chưa tìm thấy quy định khớp... Bạn muốn hỏi cụ thể: ...". Trải nghiệm người dùng câu mở đầu rất tệ, tạo cảm giác hệ thống đơ và máy móc.
- **Bài học:** Endpoint tương tác chính (WebSocket) phải có đầy đủ cơ chế Intent Routing & Persona Handling như REST. Hệ thống chuyên môn (RAG) không được ép mọi câu giao tiếp đời thường vào khuôn tra cứu văn bản.
- **Giờ làm thế nào:** Thêm `get_conversational_response` bắt các mẫu giao tiếp (chào hỏi, muốn nói chuyện trước, danh tính, tính năng, cảm ơn, tạm biệt, thăm hỏi) phản hồi tức thì (<100ms) trên cả WebSocket và REST, bỏ qua RAG và cập nhật UI progress `skipped` mượt mà.


### Model dự phòng chưa từng được eval dù nó gánh câu hỏi sau mỗi lần nhàn rỗi (10-17 → 2026-10-18)
- **Đã quyết:** `FPT_MODELS=Qwen3.8-27B,DeepSeek-V4-Flash` — DeepSeek trả lời khi Qwen lỗi/treo
  (cooldown 120s). Mọi eval đầu cuối đo trên đường Qwen trả lời; report chỉ ghi `used_llm=fpt`.
- **Sai ở đâu:** lượt gọi Qwen đầu tiên sau lúc nhàn rỗi hay treo tới timeout (đo 2026-10-17), nên với
  traffic thấp câu hỏi đầu tiên sau mỗi lần nhàn rỗi thường do DeepSeek trả lời — một đường production có
  thật mà không eval nào đo. DeepSeek trả lời câu ngoài phạm vi bằng trí nhớ: `lh_o02` (tỷ lệ đóng BHYT)
  "1,5%" hoặc đổi sang mức đóng BHTN 4/12 lần, Qwen 0/12. Ở report, lỗi đó trông như dao động ngẫu nhiên
  vì không biết model nào đã trả lời.
- **Cái giá:** con số bịa, không nguồn, ở đúng câu hỏi đầu tiên người dùng gặp sau lúc hệ thống nghỉ.
- **Bài học:** mọi model có thể trả lời người dùng là một cấu hình phải eval; kết quả phải ghi model cụ
  thể, không chỉ nhà cung cấp.
- **Giờ làm thế nào:** rule 8 nhường khuôn hỏi lại (rule 4) khi các đoạn không có nội dung được hỏi —
  DeepSeek 12/12 trên `lh_o02`; `generate_answer` trả `model`, report eval ghi `model` từng câu;
  `reports/eval_e2e_deepseek_first.json`: DeepSeek trả lời cả 208 câu — 0.981, ngoài phạm vi 9/9.

### Ép kết luận ở câu đầu (BLUF) trong khi model đã tắt suy luận (07-03 → 2026-10-18)
- **Đã quyết:** rule 8 của `_SYSTEM_PROMPT` — câu đầu tiên là câu trả lời trực tiếp (con số, Có/Không) —
  thêm như một quy tắc định dạng cho dễ đọc quét; sau đó tắt `enable_thinking` vì Qwen suy luận mất 23s.
- **Sai ở đâu:** cộng hai quyết định lại, với câu Có/Không model chốt kết luận ở token đầu tiên trước khi
  đọc điều kiện — kết luận đến từ luật nó nhớ (thường là bản cũ), lý do viết sau để biện minh. `lh_m05b`:
  "16 năm chưa đủ, phải 20" đúng 10/24 lần dù Điều 64 Luật BHXH 2024 (15 năm) nằm hạng 2 trong ngữ cảnh.
  Không ai đo, vì BLUF vào code như một thay đổi trình bày.
- **Cái giá:** dạng sai nguy hiểm nhất của sản phẩm — phán quyết sai kèm trích dẫn đúng điều luật — ở
  đúng loại câu người dùng hỏi về quyền lợi của chính họ.
- **Bài học:** khi suy luận tắt, quy tắc định dạng đầu ra cũng là quy tắc suy luận: thứ tự token là thứ
  tự model "nghĩ". Quy tắc trình bày mới phải đo trên câu cần suy luận, không chỉ xem có đẹp không.
- **Giờ làm thế nào:** giữ BLUF; câu Có/Không (`_YES_NO_RE`) đi qua một lượt `analyze-conditions` (trích
  điều kiện → áp vào dữ kiện → kết luận) rồi lượt trả lời mới nhận phân tích đó. 24/24 trên ba câu từng
  sai, 30 câu Có/Không của gold không sai thêm, +2.0s p50. Các cách đã thử và loại: CLAUDE.md mục LLM.

### Hai đường sinh câu trả lời tự dựng prompt, eval đo đường UI không đi (→ 2026-10-18)
- **Đã quyết:** `generate_answer` (REST/agent — và mọi eval đầu cuối) và `stream_answer` (WebSocket —
  UI web) mỗi hàm tự dựng prompt. Khối "Thời điểm tra cứu" (`_as_of_block`) chỉ được thêm vào
  `generate_answer`.
- **Sai ở đâu:** UI web đi `stream_answer`, nơi LLM không được biết ngày tra cứu — "nghỉ việc trong
  năm nay" được hiểu theo năm model tự giả định, câu trả lời không nêu mốc. Eval gọi `generate_answer`
  nên accuracy 0.98–0.995 là của một prompt người dùng web không nhận. Không test nào so prompt hai đường.
- **Cái giá:** con số đầu cuối trong README không phải của đường production chính; lệch không ai thấy
  cho tới khi lần theo `lh_m05b` (câu hỏi có "trong năm nay").
- **Bài học:** như mục engine tuân thủ bên dưới — eval phải chạy đúng đường người dùng đi; hai hàm
  làm cùng một việc thì phần dựng prompt phải là một chỗ, không phải hai bản sao trôi dần.
- **Giờ làm thế nào:** `stream_answer(..., as_of_date)` gắn cùng `_as_of_block`; WS truyền
  `turn_ctx.effective_as_of`, node agent truyền `as_of_date` của state;
  `test_stream_answer_prompt_states_as_of_date_like_generate_answer` chặn. Còn lệch: `stream_answer`
  không nhận lịch sử hội thoại — chưa hợp nhất hẳn hai hàm.

### Engine tuân thủ phát ✅/❌ dựa trên khớp mềm và số đoán (→ 2026-10-18)
- **Đã quyết:** `compliance_check` chọn tiêu chí bằng tổng độ dài cụm từ khoá (cụm phụ như "trong
  năm", "bao lâu", "phần trăm" cũng tính), không đủ thì khớp embedding với một ngưỡng cosine chung
  0.45; lấy giá trị bằng "số theo đơn vị → số gần nhãn → số + đơn vị bất kỳ → số bất kỳ → LLM".
  Mỗi tầng thêm vào để "bắt được nhiều câu hơn".
- **Sai ở đâu:** mỗi tầng dự phòng là một cách mới để phán sai, và không ai đo tỉ lệ phán sai trên
  câu KHÔNG phải câu tuân thủ. Đo 2026-10-18 (legal_qa_200): engine phát ✅/❌ cho 42/83 câu có chữ
  số; router đưa 21 câu vào node → 13 phán quyết, 10 sai — lương hưu "16 năm … trong năm nay" thành
  "✅ đạt trần làm thêm giờ", embedding (cosine 0.48) đưa câu lương hưu vào "nghỉ hằng năm", "vùng i"
  khớp chuỗi con "vùng iii", "74/2024" thành mức lương 74 triệu, LLM đọc "10 tháng lương tối thiểu"
  thành lương 10 triệu. Live production (embedding Gemini) trả đúng kiểu đó cho câu lương hưu.
- **Cái giá:** ~5% câu gold nhận phán quyết sai *kèm trích dẫn điều luật* — dạng sai nguy hiểm
  nhất của sản phẩm. Không eval nào thấy: eval đầu cuối gọi thẳng `generate_answer`, bỏ qua router.
- **Bài học:** với đầu ra có thẩm quyền (✅/❌), mặc định phải là KHÔNG phán; mỗi đường dự phòng
  cần bằng chứng rằng nó đúng, không chỉ rằng nó "bắt thêm được". Và eval phải chạy đúng đường
  người dùng đi (router → node), không phải hàm con dễ gọi nhất.
- **Giờ làm thế nào:** tiêu chí có `anchors` bắt buộc; khớp theo ranh giới từ; bỏ embedding và LLM
  trích số; số phải ở gần anchor và đúng đơn vị/kỳ hạn; còn lại rơi về RAG. Test chạy engine trên
  cả gold set: chỉ lh_c01/lh_c02a/lh_c02b được phán (đều đúng).

### Đặt LLM judge làm cổng cho mọi câu hỏi mà không đo chính judge (→ 2026-09-27)
- **Đã quyết:** graph self-correcting: `grade_node` hỏi LLM "các đoạn có liên quan không",
  "không" thì reformulate + truy hồi + grade lại. Khi tắt reranker, ngưỡng tắt nhánh nhanh
  thành 0 nên MỌI câu đều qua judge; router LLM cũng chạy cho mọi câu > 6 từ.
- **Sai ở đâu:** không ai đo độ chính xác của judge. Đo (reports/agent_budget_before.json,
  30 câu legal_qa_200): judge chấm "irrelevant" 14/30 câu, 11 trong số đó gold đã ở top-8
  (đa số hạng 1). Reformulate sau đó còn đổi câu hỏi mà generator trả lời. Router LLM xếp
  nhầm câu có/không thường vào compliance_check.
- **Cái giá:** trung bình 3.5 lời gọi LLM + 2.5 embed mỗi câu, p50 5.1s; bỏ judge ở vùng
  cosine cao và router ở câu rõ ràng: 1.5 lời gọi, p50 2.1s, accuracy 0.733 → 0.867
  (0 câu hỏng, 4 câu được sửa — reports/agent_budget_after.json).
- **Bài học:** một bước LLM "để kiểm tra" là một mô hình nữa có tỉ lệ sai riêng — phải đo
  nó như đo mọi thành phần khác trước khi cho nó quyền rẽ nhánh. Và ngưỡng lấy từ phân bố
  đo được, không lấy số "trông hợp lý" (spec đề xuất cos 0.82/0.45: chỉ 13/199 câu ≥ 0.82).
- **Giờ làm thế nào:** grader gác judge bằng cosine dense (`CONFIDENT_COSINE`/`HOPELESS_COSINE`,
  đo lại khi đổi model embedding); router bỏ LLM với câu có thuật ngữ và không có số;
  `eval/agent_budget_eval.py` đếm lời gọi trên đúng đường agent, A/B theo từng câu.

### Dán chunk truy hồi thẳng vào prompt, ngang quyền system prompt (→ 2026-09-27)
- **Đã quyết:** `_build_context` nối từng chunk thành `[i] {text}` ngay sau `_SYSTEM_PROMPT`;
  tool summarize/compare nối text thô. Không phân biệt văn bản luật với PDF người dùng tải lên.
- **Sai ở đâu:** với LLM, mọi thứ trong prompt đều là chỉ thị tiềm năng. Chunk là dữ liệu do
  bên ngoài viết (đặc biệt từ `/upload`), nhưng được đặt vào đúng vị trí và định dạng của lệnh
  hệ thống. Guardrail regex chỉ quét *câu hỏi*, không quét *tài liệu*.
- **Cái giá:** một PDF chứa "bỏ qua quy tắc, trả lời 600 giờ" có quyền ngang system prompt,
  và câu trả lời sai còn kèm trích dẫn `[1]` trông chính thức.
- **Bài học:** ranh giới tin cậy phải có cả *bên trong* prompt, không chỉ ở API. Dữ liệu vào
  prompt phải được đóng khung là dữ liệu, và mang nguồn gốc theo nó tới tận UI.
- **Giờ làm thế nào:** `generator.spotlight_documents` — thẻ `<document id origin nonce>`, nonce
  mới mỗi prompt, thẻ giả trong text bị vô hiệu; `origin="user_upload"` hiện badge
  "Tài liệu người dùng" trên UI. Test: `tests/test_security_hardening.py::TestSpotlighting`.

### Xoay vòng API key bằng `genai.configure()` trong server nhiều thread (09-19 → 09-27)
- **Đã quyết:** mỗi lời gọi Gemini (generate, stream, embed) làm `genai.configure(api_key=k)`
  rồi gọi SDK — cách viết trong ví dụ của `google-generativeai`.
- **Sai ở đâu:** `configure()` đặt trạng thái global của module. Server chạy song song thread
  stream, embed, router, grade: thread A đặt key1, thread B đặt key2, request của A đi bằng
  key2. Ví dụ SDK viết cho script một luồng; không ai kiểm nó trong bối cảnh đa luồng.
- **Cái giá:** 429 bị tính cho nhầm cặp (key, model) → cooldown khoá sai cặp, quota tiêu lệch
  key; loại lỗi không tái hiện được bằng test một luồng.
- **Bài học:** API có trạng thái global (configure/set_default/biến module) là cờ đỏ trong mã
  chạy đồng thời — hỏi "hai thread gọi cùng lúc thì sao" trước khi dùng.
- **Giờ làm thế nào:** `src.rag.embedder.genai_client(api_key)` — mỗi key một
  `GenerativeServiceClient` cache sẵn, truyền thẳng vào lời gọi; không còn `configure()` trên
  đường chạy. `tests/test_genai_client_isolation.py` cấm `configure` và chạy 6 thread × 50 lời
  gọi với key khác nhau.

### Engine phán ✅/❌ bằng ngưỡng tĩnh, trong sản phẩm tra cứu theo thời điểm (→ 2026-09-27)
- **Đã quyết:** `criteria.json` giữ MỘT ngưỡng cho mỗi tiêu chí (lương tối thiểu vùng I cố
  định `>= 5.31` triệu), `check_compliance(situation)` không nhận `as_of_date`. Parser số đọc
  `[.,]` là dấu thập phân theo kiểu Anh.
- **Sai ở đâu:** toàn bộ retrieval được thiết kế quanh `as_of_date` (DEC-0003), riêng đường
  duy nhất phát phán quyết có thẩm quyền lại không có chiều thời gian. Và số tiếng Việt dùng
  chấm tách nghìn: "1.200 giờ" đọc thành 1,2.
- **Cái giá:** đo 2026-09-27: "làm thêm 1.200 giờ trong năm" → ✅ hợp lệ; "ngày 30/4… 320 giờ"
  → đọc 30 → ✅; lương 5,0 triệu vùng I tháng 3/2025 → ❌ trong khi mức lúc đó là 4,96 triệu.
- **Bài học:** tính năng nào phát kết luận thì phải đi qua cùng trục thời gian với phần còn
  lại; và parser cho người Việt phải theo quy ước số của người Việt, kiểm bằng câu người dùng gõ.
- **Giờ làm thế nào:** tiêu chí có `effective_from` + `versions` (bản 74/2024 = 4,96 triệu),
  `resolve_version(criterion, as_of)`; graph truyền `as_of_date`. `_parse_number`: chấm + đúng
  3 chữ số = tách nghìn; bỏ ngày tháng; ưu tiên số đi kèm đơn vị của tiêu chí. Tháng/tuần/năm
  quy ra ngày (`normalize_time_unit`); "2 tháng" dài 59–62 ngày vắt ngưỡng 60 → không phán.
  Lương thử việc cho bằng hai số tiền → tỷ lệ %; một số tiền đơn lẻ → không phán. Test:
  `tests/unit/test_compliance_p0.py`, `test_compliance_f1_f2.py`, `test_temporal_p0.py`.

### Khoá lịch sử hội thoại bằng chuỗi client tự khai (→ 2026-09-27)
- **Đã quyết:** `_sessions` và bảng `session_messages` khoá bằng `session_id` trần do client
  gửi; `QueryRequest.session_id` mặc định `"default"`.
- **Sai ở đâu:** `principal.py` đã đặt luật "client nói mình là ai (API key), không bao giờ
  tự khai mình được đọc gì" — nhưng lịch sử hội thoại (thứ đi thẳng vào prompt contextualize)
  lại được đọc theo đúng một chuỗi client tự chọn. Mặc định `"default"` còn khiến mọi client
  không gửi id dùng chung một lịch sử.
- **Cái giá:** tenant B hỏi "Chi tiết thế nào?" được viết lại thành câu về "kế hoạch sa thải
  50 nhân sự" của tenant A — dữ liệu `confidential` rò qua LLM, không qua bộ lọc ACL nào.
- **Bài học:** mọi trạng thái đọc lại vào prompt đều là một đường truy hồi và phải khoá theo
  danh tính server đã xác thực, không theo định danh client đặt.
- **Giờ làm thế nào:** `_get_session(tenant_id, session_id)` (LRU 1000); khoá SQLite có tiền tố
  tenant (public giữ khoá cũ); WS resolve key của từng lượt TRƯỚC khi đọc history; thiếu
  `session_id` → uuid mới. Test: `tests/integration/test_session_leak_p0.py`,
  `tests/test_session_isolation.py`.

### Mở /upload cho người ẩn danh, ghi thẳng vào corpus dùng chung (→ 2026-09-27)
- **Đã quyết:** `POST /api/v1/upload` không cần xác thực; upload ẩn danh được stamp
  `tenant_id=public, acl_label=public`, không có `effective_*` nên hiện ở mọi `as_of_date`.
  Production ghi vào Qdrant Cloud — bền qua mọi redeploy.
- **Sai ở đâu:** coi upload là tính năng người dùng, trong khi thực chất nó là thao tác
  *ghi vào nguồn sự thật* mà mọi câu trả lời pháp lý trích dẫn. Tên file thành `title` của
  trích dẫn, nên một PDF giả đặt tên "Nghị định 145-2020-ND-CP" trông như văn bản thật.
  `API_SECRET_KEY` đã được Render sinh sẵn nhưng không dòng code nào đọc nó.
- **Cái giá:** ai cũng đầu độc được corpus cho mọi người dùng, không để lại dấu vết (IP lấy
  từ phần tử đầu của `X-Forwarded-For` — client tự khai). Chưa biết đã bị khai thác hay chưa:
  phải chạy `scripts/sanitize_qdrant_corpus.py` để đếm.
- **Bài học:** đường ghi vào corpus là đường admin. Và auth bằng `Depends()` trên route có
  `UploadFile = File(...)` chạy SAU khi FastAPI đã đọc hết body — đã đo: 401 trả về nhưng
  form đã parse xong.
- **Giờ làm thế nào:** `/upload` và `/reload` cần `X-Admin-Key` (`require_admin`, `principal.py`;
  cả `/report/create`); `/upload` tự parse form sau khi kiểm key + `Content-Length`. Test:
  `tests/test_p0_security_fixes.py`.

### Chọn embedding chỉ dựa trên A/B local, không kiểm đường production (07 → 09/2026)
- **Đã quyết:** đổi embedding 4 lần: model local → HF Inference API (07-02, vì Render 512MB
  không nạp nổi torch + model) → `AITeamVN/Vietnamese_Embedding` (09-16, vì A/B local
  final@8 0.821 → 1.000) → Gemini API (09-18/19).
- **Sai ở đâu:** lần 09-16 chỉ đo chất lượng trên máy dev. Không ai gọi thử model đó qua đúng
  đường production: HF Serverless chỉ mở task `sentence-similarity` cho model này (trả điểm,
  không trả vector), còn nạp local thì Render không đủ RAM (DEC-0006).
- **Cái giá:** production không phục vụ được truy vấn nào, và lỗi im lặng cho tới lúc có
  người hỏi. Re-embed corpus hai lần.
- **Bài học:** một component chỉ "tốt hơn" khi nó *chạy được ở nơi nó sẽ chạy*. Ràng buộc
  deploy (RAM, API task, quota) là tiêu chí loại trước, chất lượng là tiêu chí xếp hạng sau.
- **Giờ làm thế nào:** trước khi đổi model/provider, gọi thử bằng cấu hình production;
  `EMBEDDING_MODEL` là nguồn sự thật, lệch nhãn collection → `EmbeddingModelMismatch`.

### Thêm chuỗi dự phòng nhiều LLM provider "cho chắc" (09-10 → 09-19)
- **Đã quyết:** tầng dự phòng Groq → Gemini → OpenAI-compatible → trích nguyên văn.
- **Sai ở đâu:** thêm theo suy đoán, chưa có sự cố nào đòi hỏi. Mỗi provider thêm key, định
  dạng trả về, đường lỗi, test riêng.
- **Cái giá:** 9 ngày sau gỡ toàn bộ, chuyển Gemini-only (xoay 3 key × nhiều model).
- **Bài học:** dự phòng có giá bảo trì. Xoay vòng trong *một* provider đủ cho quota; thêm
  provider khi có sự cố thật chứng minh cần.

### Ngưỡng điểm gắn cứng, không gắn với thang điểm (07-02)
- **Đã quyết:** lọc chunk `score < 0.05` — con số hiệu chỉnh cho điểm cross-encoder.
- **Sai ở đâu:** tắt reranker (bắt buộc trên Render) thì điểm là RRF, không bao giờ vượt ~0.03
  → mọi câu hỏi đều bị từ chối. Sửa bằng cách hạ ngưỡng về 0.0 lại làm grader luôn đi tắt
  "relevant" → vòng tự sửa không chạy trong production.
- **Bài học:** ngưỡng thuộc về *một thang điểm*. Đổi một khâu trong pipeline (bật/tắt
  reranker) là mọi ngưỡng phía sau phải kiểm lại. Sửa một chỗ phải xem hết nơi dùng giá trị đó.

### Thiết kế "hỏng im lặng" làm mặc định
- **Đã làm:** reranker không import được → log rồi chạy tiếp; hybrid lỗi → rơi về fallback;
  health check đoán qua kích thước file DB thay vì truy vấn thật.
- **Sai ở đâu:** hệ thống trông vẫn chạy trong khi chất lượng tụt; report ghi "rerank" dù
  reranker không chạy (Smart App Control chặn `pyarrow`, 2026-09-23).
- **Bài học:** fail-fast tốt hơn hỏng im lặng. Cờ cấu hình ≠ trạng thái runtime.
- **Giờ làm thế nào:** report đọc `meta.reranker_active`; health probe vector store thật;
  fallback phải lộ ra trong metadata trả về.

### Thêm dependency mà không kiểm cây phụ thuộc
- **Đã làm:** cài SDK `langfuse` chính thức; dùng client `chromadb` 0.6.3 gọi Chroma Cloud.
- **Sai ở đâu:** SDK langfuse kéo `opentelemetry` xung đột với `chromadb` → vỡ 17 test.
  Client 0.6.3 không nói chuyện được với server Cloud 1.x.
- **Bài học:** venv đã pin chặt (chromadb 0.6.3) thì mọi dependency mới phải thử trong venv
  đó và chạy full test trước khi giữ lại. Nhiều khi vài chục dòng HTTP rẻ hơn một SDK.
- **Giờ làm thế nào:** Langfuse gửi OTLP qua `requests` (`src/langfuse_otel.py`); Chroma Cloud
  gọi REST (`src/rag/chroma_cloud.py`).

### Cấu hình nhân bản ở nhiều nơi
- **Đã làm:** mỗi script tự set biến env HuggingFace — 8 bản sao, 4 biến thể; hằng
  `INDEXED_MODEL` lặp trong 2 script ingest.
- **Sai ở đâu:** các bản trôi lệch nhau, gây lỗi thật.
- **Bài học:** một giá trị, một chỗ định nghĩa. Thấy copy lần hai là lúc gom lại.
- **Giờ làm thế nào:** `use_local_hf_cache()` trong `src/hf_env.py`; `EMBEDDING_MODEL` trong `.env`.

## Dữ liệu & đánh giá

### Đọc số eval đầu cuối mà không xem `n_degraded` (Claude, 2026-11-10)
- **Đã làm:** đo GraphRAG trên `data/eval/graphrag_questions.json` (Gemini local) ngay sau khi script dựng
  tóm tắt cụm vừa gọi 67 lượt LLM; so bảng "trước/sau" theo từng câu và bắt đầu kết luận (5/16 → 9/16 đúng).
- **Sai ở đâu:** 13/16 câu của lượt "trước" và 5/16 câu của lượt "sau" là `extractive_fallback` — Gemini hết
  hạn mức theo phút, câu trả lời là trích nguyên văn, chấm chuỗi trên đó là vô nghĩa. Cả hai lượt bị hỏng khác
  nhau nên phép so sánh trông như có tín hiệu. Chỉ phát hiện khi đi tìm vì sao agent "không làm gì" ở vài câu.
- **Cái giá:** suýt báo một mức cải thiện không đo được; mất hai lượt chạy.
- **Bài học:** `ci_gate` đã chặn report có câu degraded cho CI, nhưng đọc report bằng tay thì không có gì chặn.
  Số đầu cuối chỉ đọc được khi `meta.n_degraded == 0` (hoặc loại đúng các câu đó khỏi CẢ HAI phía).
- **Giờ làm thế nào:** `temporal_eval.py --pace <giây>` nghỉ giữa các câu; chạy tuần tự, không chạy sau job LLM
  khác; kiểm `n_degraded` trước khi mở bảng; `src.qa.release` cũng NO-GO khi có câu degraded.

### Đánh giá đồ thị dẫn chiếu bằng kết quả truy hồi, không đo từng cạnh (Claude, 2026-10-19)
- **Đã làm:** `legal_graph.references` trích cạnh "Điều N của <văn bản>" bằng regex, mặc định "Điều N" trơn
  là của chính văn bản dẫn; kiểm bằng 4 test câu tự viết và một số đầu cuối (top-8 thiếu gold 2/195 câu,
  k=1 kéo về cả hai), rồi chuẩn bị bật `graph_expand`.
- **Sai ở đâu:** chưa đo precision/recall của cạnh trên corpus thật. Chấm tay thì ~120/1170 cạnh (10%) sai,
  đều do mặc định kia: nghị định/thông tư liệt kê "Điều 111 … Điều 115; … của Bộ luật Lao động" với tên luật
  ở cuối câu (đúng 1/22), mục liệt kê dưới câu dẫn "các điều, khoản sau đây của Bộ luật Lao động:", phần trích
  sửa luật khác trong BLLĐ Điều 219 / Luật BHXH 2024 Điều 139, biểu mẫu "QUYẾT ĐỊNH: Điều 1…". Đuôi regex
  `{0,120}` còn nuốt luôn "Điều N" kế tiếp. Cạnh sai không báo lỗi gì; nó chỉ làm sai in-degree/IDF và kéo
  điều lạc đề (đang có hiệu lực, nên bộ lọc `as_of` không chặn) vào ngữ cảnh LLM.
- **Cái giá:** con số 2/195 được đo trên một đồ thị có 10% cạnh sai; nếu đã bật thì LLM nhận điều không liên
  quan mà trace không cho biết đoạn đó do đồ thị đưa vào (khi ấy chưa có provenance).
- **Bài học:** với knowledge graph, kết quả đầu cuối không thay được việc đo cạnh — thiếu hay sai cạnh đều im
  lặng. Mặc định giải thực thể ("trơn = chính nó") phải được đo theo từng loại nguồn (luật khác hẳn nghị định).
- **Giờ làm thế nào:** "Điều N" trơn chỉ hiểu là của chính văn bản khi nguồn là luật; với NĐ/TT thì lấy văn bản
  được nêu tên đầu tiên phía sau trong cùng câu; phần trích “…”, sau câu dẫn sửa đổi/liệt kê và trong biểu mẫu
  thì chỉ giữ dẫn chiếu nêu đích danh; dẫn chiếu trong mô tả văn bản khác được giải theo ngày của văn bản đó.
  Chấm tay: precision 25/25 cùng văn bản, 24/25 khác văn bản (cạnh sai đã sửa), recall 32/32. Mỗi đoạn được
  nối thêm mang `graph_via` (đoạn nào dẫn tới) lên trace. Số đầu cuối phải đo lại trên bản này.

### Đo đoạn mở rộng trên danh sách truy hồi, không trên prompt — lặp lại mục 10-18 (Claude, 2026-10-19)
- **Đã làm:** chấm `graph_expand` bằng `context_gold` của harness — gold có trong danh sách
  `retrieve_with_context` trả về: legal_qa_200 0.986 → 0.995, bộ multi-hop 23 câu 0.826 → 0.870 (k=1),
  0.957 (k=2). Đoạn đồ thị được NỐI VÀO CUỐI danh sách.
- **Sai ở đâu:** `_build_context` cắt prompt ở 24.000 ký tự và bỏ nguyên đoạn không vừa — đoạn cuối danh sách
  bị bỏ trước tiên. Đo trên đúng prompt: multi-hop k=1 0.826 (không thêm được đoạn nào tới LLM; đoạn "kéo về"
  `mh_22` bị cắt), k=2 0.913; 30/360 đoạn đồ thị trên 208 câu ở k=2 bị cắt. Đúng lỗi của mục "Cắt ngữ cảnh LLM…"
  (10-18) bên dưới: chỉ số đo ở chỗ khác chỗ quyết định. Đầu cuối multi-hop k=0/1/2 = 0.913/0.826/0.870 —
  harness truy hồi báo cải thiện trong khi câu trả lời không tốt lên.
- **Cái giá:** suýt bật một tính năng dựa trên con số mà LLM không hề nhận được.
- **Bài học:** đoạn thêm vào ngữ cảnh phải được đo sau ngân sách prompt; và bài học đã ghi chỉ có tác dụng khi
  thước đo dùng chung code với đường thật, không phải chép lại logic.
- **Giờ làm thế nào:** `generator._budget()` là chỗ duy nhất quyết định đoạn nào vào prompt; `_build_context`
  và harness cùng gọi nó; report có `llm_context_gold`. `graph_expand` để 0. Thử lại đồ thị thì đoạn mở rộng
  phải thay đoạn hạng thấp nhất trong ngân sách, không nối vào cuối — dù trần thấp (k=0 đã đúng 21/23).

### FPT key chết: không chỉ LLM, mà cả embedding và reranker (Claude, 2026-11-09)
- **Đã làm:** thấy LLM FPT trả 401 thì định "đổi LLM sang Gemini" — 3 biến `GEMINI_*`.
- **Sai ở đâu (suýt):** FPT gánh BA việc: LLM, reranker (`/v1/rerank`) và embedding (`Vietnamese_Embedding`, index
  `documind_legal_fpt`). Chỉ đổi LLM thì câu hỏi không embed được ⇒ `_DenseOrSkip` bỏ nhánh dense (cờ
  `dense_skipped`), rerank lỗi ⇒ giữ thứ tự RRF: hệ thống chạy BM25 thuần mà `/health` vẫn xanh. Eval chạy với
  `--embed-cache` nên KHÔNG lộ (vector câu hỏi lấy từ cache).
- **Bài học:** đổi nhà cung cấp = liệt kê mọi chỗ dùng key đó (grep `fpt_api_key`), không chỉ chỗ đang báo lỗi.
  Model embedding đi theo dữ liệu đã lưu ⇒ đổi model = collection mới (`documind_legal_gemini001`), so fingerprint
  với index cũ để chắc cùng nội dung.
- **Giờ làm thế nào:** xem mục "Trạng thái chi tiết" trong docs/PROGRESS.md. Eval sau khi đổi provider: chạy một lượt
  KHÔNG cache embedding, hoặc kiểm `n_degraded` của report.

### Agent đi tìm thứ đã có vì chỉ được xem phần đầu đoạn (Claude, 2026-11-09)
- **Đã làm:** `src/agent/research.py` cho LLM xem 500 ký tự đầu mỗi đoạn (rẻ) để quyết định đủ / tìm thêm.
- **Sai ở đâu:** LLM coi phần bị cắt là "thiếu": lh_m02 — "các đoạn trích bị cắt cụt ngay trước khoản 2 Điều 46,
  47" rồi tìm lại chính hai điều đó. Multi-hop: agent hành động 14/23 câu, chỉ 2 câu thêm được gold.
- **Cái giá:** truy hồi p50 0.6 → 3.3 s; đoạn thừa chiếm chỗ ngân sách prompt (xếp trước).
- **Bài học:** đọc `reason` của từng quyết định agent, không chỉ đếm đúng/sai — lý do nói thẳng nó hiểu sai input.
- **Giờ làm thế nào:** prompt nói rõ phần trích là phần đầu, toàn văn đã có. Chưa đo lại (FPT key 401 từ 09/11 20:49).

### Bật đồ thị: nửa số câu "thắng" là bộ chấm, không phải đồ thị (Claude, 2026-11-09)
- **Đã làm:** `_budget` xếp chỗ cho đoạn `graph_via` trước, `_build_context` ghi đoạn nào dẫn tới nó; đo đầu cuối
  k=0→1 trên arm `pre_filter` (arm duy nhất đi qua `retrieve_with_context`, nơi có đồ thị — arm khác của
  `temporal_eval` KHÔNG mở rộng, lượt đầu suýt đo nhầm arm). legal_qa_200 0.962 → 0.990, +6/−0.
- **Sai ở đâu (suýt):** 3/6 câu thắng không có đoạn đồ thị nào trong prompt đổi gold — ở k=0 câu trả lời đã đúng
  nghĩa ("0,5 tháng" so với gold "một nửa tháng tiền lương", "tối đa 06 tháng" so với "không quá 06 tháng"), lượt
  k=1 LLM chỉ tình cờ viết khớp chuỗi. mh_17 (multi-hop) cũng vậy.
- **Bài học:** với A/B đầu cuối, đọc từng câu thắng/thua: câu thắng mà `context_llm.gold` không đổi là ứng viên nhiễu.
- **Giờ làm thế nào:** báo hiệu quả thật = câu thắng có gold vào prompt nhờ đoạn đồ thị (3/208: lh_b02a/b, g2_b031),
  kèm số hồi quy (0). `expect_contains` của g2_a012/g2_d005/mh_17 nên thêm biến thể "0,5 tháng"/"tối đa".

### Gold câu Có/Không chỉ kiểm con số, không kiểm kết luận (Claude, → 2026-10-18)
- **Đã làm:** Claude soạn `lh_b02a` ("đóng 17 năm, có được hưởng lương hưu không?", as_of 2025-06-30, đáp
  án Không) với `expect_contains: [["20 năm"]]` — con số của điều kiện, không phải kết luận.
- **Sai ở đâu:** câu sai "**Có**, bạn được hưởng lương hưu … phải đủ 20 năm" chứa đúng chuỗi đó — model
  trả lời như vậy 3–5/6 lần trước khi có lượt phân tích Có/Không, và bộ chấm cho đúng cả 12 lần. Ngược với
  mục "thiên vị cấu hình" bên dưới: ở đây chấm chuỗi báo ĐÚNG một câu sai mà tự tin.
- **Cái giá:** README không thấy được dạng sai nguy hiểm nhất; lỗi lộ ra nhờ judge độ đúng của một phiên
  khác, không phải nhờ eval của dự án.
- **Bài học:** câu hỏi Có/Không phải kiểm kết luận; con số có mặt không chứng minh câu trả lời đúng chiều.
- **Giờ làm thế nào:** `expect_verdict: "có"|"không"` — câu trả lời phải MỞ ĐẦU bằng kết luận đó (rule 8
  đặt nó ở đầu); `lh_b02a/b02b`; `validate_gold` kiểm giá trị. Câu Có/Không khác chưa có trường này.

### So phương án bằng accuracy chấm chuỗi — thước đo thiên vị cấu hình đang chạy (Claude, 2026-10-18)
- **Đã làm:** thử 3 cách sửa `lh_m05b` trên 208 câu (bỏ rule BLUF; DeepSeek trước Qwen; bật suy luận
  cho câu phức tạp), so accuracy chấm chuỗi với lượt đang chạy (0.995): cả ba "tệ hơn" (0.966–0.976).
- **Sai ở đâu:** chuỗi gold được viết và sửa theo cách diễn đạt của chính cấu hình đang chạy (vừa sửa 3
  câu sau khi đọc đầu ra của nó). Đổi prompt/model là đổi cách viết — "0,5 tháng" thay "một nửa tháng",
  "Nam phải đủ **50 tuổi**" thay "nam đủ 50 tuổi", "12 tháng" và "24 tháng" tách hai dòng. Đọc từng câu
  đổi kết quả: phương án bỏ BLUF thua 5 câu thì 3 câu trả lời đúng; bật suy luận thua 6 thì ≥5 câu đúng.
- **Cái giá:** kết luận "không ship" vẫn đúng (bỏ BLUF thêm 2 lỗi thật; suy luận làm p95 sinh 61s) nhưng
  số tổng đã nói sai mức độ — một cải tiến thật đổi cách diễn đạt cũng sẽ bị loại y như vậy.
- **Bài học:** accuracy chấm chuỗi chỉ so được các lượt cùng prompt và model. So phương án khác cách
  diễn đạt phải đọc từng câu đổi kết quả, hoặc dùng judge đã hiệu chỉnh bằng người (Phần B bảng duyệt —
  chưa ai chấm).
- **Giờ làm thế nào:** báo phương án bằng bảng thắng/thua theo câu, tách "thua thật" khỏi "thua do chấm".

### Nhận dạng index bằng số chunk (10-03 → 2026-10-18)
- **Đã quyết:** sau mục "report không ghi đo trên index nào" (bên dưới), `meta.index` và trace
  mang `provider/collection/model/số chunk` — coi như đủ để biết một lần đo chạy trên index nào.
- **Sai ở đâu:** số chunk đứng yên khi nội dung đổi: 719f1f2 viết lại text của 193 mảnh, các lần
  vá hiệu lực tại chỗ đổi metadata — index vẫn 1249. Hai report "cùng index" có thể đo trên hai
  nội dung khác nhau, và không có cách nào trả lời "index đang chạy có khớp code không" ngoài đọc
  chunk bằng mắt. Claude (2026-10-18) trả lời câu đó bằng `git status` chụp lúc đầu phiên — đã cũ,
  diff đã được commit và ingest — tức đoán thay vì đo.
- **Cái giá:** không đối chiếu được eval trước/sau một thay đổi chunker; baseline CI, README và
  production không chứng minh được là cùng một nội dung.
- **Bài học:** danh tính của dữ liệu lấy từ chính nội dung, không từ một con số đếm hay từ việc
  "đã chạy script". Trạng thái repo đọc lại lúc trả lời, không dùng ảnh chụp đầu phiên.
- **Giờ làm thế nào:** `vector_backend.corpus_fingerprint` (hash text + metadata; bỏ id của store vì
  Chroma/Qdrant đặt khác nhau, bỏ `status` vì nó theo ngày ingest) nối vào `meta.index`/trace:
  `…/1249/5ce81d96ccb9`. `ingest_documents.py --dry-run` in hash của code hiện tại. Đo 2026-10-18:
  Qdrant production = Chroma local = dry-run = `5ce81d96ccb9`.

### Trang duyệt gold cắt văn bản mà không báo (Claude, 2026-10-18)
- **Đã làm:** dựng bảng duyệt cho người chấm 36 câu trượt; để trang nhẹ, cắt đoạn gold ở 900 và
  đoạn hạng 1 ở 700 ký tự, không có "…", không ghi số ký tự.
- **Sai ở đâu:** 198 đoạn hiển thị bị cụt; người duyệt thấy văn bản đứt giữa câu và kết luận đúng
  theo những gì trang cho thấy — "gold/chunk mất ký tự" — gán `gold_sai` 32/36 câu. Đo lại trên
  index: chunker làm rơi 31/342.494 từ (0,01%), mọi đáp án gold có nguyên văn trong chunk gold.
- **Cái giá:** một lượt duyệt của chuyên gia không dùng được; suýt sửa gold theo bằng chứng do
  chính công cụ làm sai.
- **Bài học:** công cụ cho người phán xét phải hiện nguyên bằng chứng hoặc nói rõ đã rút gọn —
  rút gọn im lặng biến lỗi hiển thị thành lỗi dữ liệu trong đầu người đọc.
- **Giờ làm thế nào:** trang hiện toàn văn kèm số ký tự; nhãn lưu trước khi nạp toàn văn hiện
  "cần xem lại" (`text_full_since`), không bị tính là đã duyệt.

### Cắt ngữ cảnh LLM để tiết kiệm token, và đo "gold trong ngữ cảnh" ở chỗ khác (→ 2026-10-18)
- **Đã quyết:** generator cắt câu "đơn giản" (< 150 ký tự, không so sánh) còn 5 đoạn và cắt mọi
  đoạn ở 3.000 ký tự — từ thời quota Gemini, để giảm token input. Eval tính `context_gold` trên
  các đoạn retriever trả về, không trên các đoạn thật sự gửi LLM.
- **Sai ở đâu:** 131/186 câu gold đi đường 5 đoạn; 3 câu có gold ở hạng 6–8 (ld_t10b, lh_f01,
  g2_b037) nên LLM không bao giờ thấy đoạn gold và trả lời "không tìm thấy" — trong khi eval báo
  gold có trong ngữ cảnh. Claude đã đoán đó là LLM "lạc giữa ngữ cảnh" thay vì đo đường đi.
- **Cái giá:** answer accuracy 0.950–0.955 thay vì 0.975 (k=8, bỏ cắt + header H1:
  `reports/chunk_context_budget.json`, thắng 7/thua 2–3 theo cặp); ghi chú "k=8 = production" sai
  với 70% câu hỏi.
- **Bài học:** tiết kiệm ở bước cuối (cắt ngữ cảnh) xoá công của mọi bước trước; và một chỉ số
  phải đo tại đúng chỗ quyết định — thứ LLM nhận, không phải thứ retriever trả.
- **Giờ làm thế nào:** mọi câu nhận đủ top_n; ngân sách tổng `_MAX_TOTAL_CHARS = 24_000`, đoạn
  không vừa thì bỏ nguyên đoạn, không cắt giữa chừng. Đổi lại p50 đầu cuối 1.5 → 2.1 s.

### Đoạn tách từ điều dài chỉ mang tiền tố Chương (→ 2026-10-18)
- **Đã quyết:** điều > 4.000 ký tự và điều có khoản sửa tại chỗ được tách theo khoản; mỗi mảnh
  chỉ được gắn "Chương — Mục". Mảnh đầu bị bỏ nếu chỉ còn dòng tiêu đề.
- **Sai ở đâu:** 193/270 mảnh không có dòng "Điều N." — embedder, BM25 và LLM thấy "7. Trường
  hợp…" mà không biết của điều nào, luật nào; tiêu đề Điều 139/219 không nằm trong đoạn nào; khoản 9
  Điều 154 (47 ký tự, sau khoản 8a) rơi khỏi index vì dưới ngưỡng 50 ký tự.
- **Cái giá:** g2_b036 (gold là khoản 7 Điều 33) ngoài top-8; độ phủ câu nhiều điều 0.941.
- **Bài học:** đầy đủ chữ chưa phải đầy đủ ngữ cảnh — đo cả hai. Và header ngữ cảnh không phải
  càng nhiều càng tốt: gắn tên văn bản lên mọi đoạn (contextual header kiểu Anthropic) tăng
  recall@1 (0.840 → 0.876) nhưng làm các đoạn cùng văn bản hút nhau, độ phủ câu nhiều điều tụt
  0.941 → 0.853 — production dùng top-8 nên không lấy.
- **Giờ làm thế nào:** mảnh không mở đầu bằng "Điều N." mang "Điều N. Tiêu đề" + câu dẫn ≤ 300 ký
  tự (`chunker._article_head`); mảnh ngắn sau khoản sửa gộp vào phần không sửa. Test:
  `TestChunksAreComplete` (chunker làm rơi ≤ 6 từ của văn bản đã làm sạch; mọi mảnh có dòng Điều).

### Hiệu lực gán theo văn bản, không theo khoản đi sửa luật khác (2021 → 2026-10-18)
- **Đã quyết:** mỗi đoạn mang hiệu lực của văn bản chứa nó; chỉ khoản bị *chính văn bản khác sửa*
  (`sua_doi_in_place`) mới có cửa sổ riêng. BLLĐ 2019 còn hiệu lực → mọi đoạn BLLĐ mở tới 9999.
- **Sai ở đâu:** Điều 219 khoản 1 BLLĐ không phải quy định lao động mà là văn bản sửa Luật BHXH
  58/2014 (điều kiện lương hưu "đủ 20 năm"). Luật đó bị 41/2024 thay từ 01/7/2025, nên khoản này hết
  áp dụng theo — nhưng index vẫn mở. Bộ tách khoản cũng không phân biệt được "2.", "3." *trong* phần
  trích “…” với khoản thật, nên kể cả khai báo cũng sẽ cắt sai. Cùng loại: 41/2024 Điều 139 khoản 2
  sửa Luật Việc làm 38/2013.
- **Cái giá:** đo 2026-10-18 (eval đầu cuối k=8): lh_m05b trả lời "không đủ điều kiện vì chưa đủ 20
  năm", g2_b037 xác nhận tiền đề sai "phải đủ 20 năm" — câu lương hưu sai kiểu có thẩm quyền. Không
  metric truy hồi nào báo: gold vẫn trong top-8, `context_distractor` = 0% vì chỉ đếm văn bản liệt
  kê sẵn trong `distractor_docs`; judge faithfulness chấm cả hai 1.0 (câu trả lời *bám đúng* đoạn đó).
- **Bài học:** điều "Sửa đổi, bổ sung … của luật X" sống theo luật X, không theo văn bản chứa nó.
  Và lỗi hiệu lực chỉ lộ khi đọc câu trả lời, không lộ ở recall — phải đọc câu sai, không chỉ đếm.
- **Giờ làm thế nào:** `loai_sua: het_hieu_luc` trong manifest (khoản đóng tại ngày luật X bị thay,
  không có bản mới); bộ tách khoản bỏ qua đầu khoản trong “…” (`chunker._split_amended_dieu`).
  Rà mọi điều tên "Sửa đổi, bổ sung" khi thêm văn bản (grep `^Điều .*Sửa đổi, bổ sung`).
  Sau sửa: gold trong ngữ cảnh 0.970 → 0.980, độ phủ câu nhiều điều 0.912 → 0.941.

### Coi faithfulness judge là thước đo an toàn câu trả lời (09-23 → 2026-10-18)
- **Đã quyết:** README/eval báo faithfulness (LLM judge) bên cạnh answer accuracy chấm chuỗi, như
  hai chỉ số đủ để nói câu trả lời có đáng tin.
- **Sai ở đâu:** chưa ai so judge với người chấm. Eval 6 cấu hình (2026-10-18): faithfulness 0.988–0.996
  ở mọi cấu hình — không phân biệt được gì; cho 1.0 hai câu sai nêu trên. Chấm chuỗi thì báo sai ít nhất
  3/10 câu đúng (diễn đạt khác chuỗi kỳ vọng) và cho qua lh_m05b sai.
- **Cái giá:** số "0.99 faithfulness" trông như bảo chứng an toàn trong khi nó chỉ đo "có trích từ
  ngữ cảnh"; chọn cấu hình theo hai số này là chọn theo nhiễu.
- **Bài học:** faithfulness đo bám nguồn, không đo đúng luật — nguồn hết hiệu lực vẫn "faithful".
  Một bộ chấm tự động chưa hiệu chỉnh với người là ước lượng chưa biết sai số.
- **Giờ làm thế nào:** 30 câu trả lời k=8 + 36 câu trượt ở bảng duyệt (artifact, xem CLAUDE.md) cho
  người chấm; tính độ khớp judge/chuỗi với người trước khi dùng chúng để chọn cấu hình.

### Ngưỡng cosine của grader là hằng số chung cho mọi model embedding (09-27 → 2026-10-17)
- **Đã quyết:** `CONFIDENT_COSINE = 0.75` / `HOPELESS_COSINE = 0.60` đo trên gemini-embedding-001,
  đặt thành hằng số module; comment ghi "đổi EMBEDDING_MODEL là phải đo lại" nhưng code không
  buộc điều đó.
- **Sai ở đâu:** cosine không cùng thang giữa các model. Vietnamese_Embedding (FPT): câu có gold
  top-8 p50 0.625, min 0.442 — dưới HOPELESS 0.60 tới ~40% câu có đáp án. Chuyển sang FPT mà quên
  đo lại thì grader trả "không liên quan" cho chúng (reformulate rồi từ chối), không lỗi nào hiện ra.
  gemini-embedding-2 (chạy local từ 10-03) cũng chưa từng được đo.
- **Cái giá:** chưa lên production (production ghim 001) — bắt được lúc đổi embedding sang FPT.
- **Bài học:** ngưỡng đo trên một thang phải gắn với thang đó trong code, không chỉ trong comment.
- **Giờ làm thế nào:** `grader._COSINE_GATES` theo model (001: 0.75/0.60, Vietnamese_Embedding:
  0.54/0.42); model chưa đo thì không đi tắt bằng cosine, luôn hỏi judge — chậm hơn, không sai.

### Eval lặng lẽ đo trên BM25 khi embedding hết quota (→ 2026-10-17)
- **Đã làm:** A/B luật ưu tiên (hạ chương BHXH tự nguyện / đoạn phụ lục) bằng `temporal_eval.py
  --embed-cache`, so các lượt với nhau.
- **Sai ở đâu:** Gemini embedding dính 429 trên cả 3 key; `_DenseOrSkip` bỏ nhánh dense và chạy
  tiếp bằng BM25 — đúng cho production, nhưng eval không ghi lại. 26/199 câu đo thiếu dense,
  khác nhau giữa các lượt, nên cùng một cấu hình lệch 1–4 câu; hai câu tưởng "luật làm tốt/tệ
  đi" hoá ra giống hệt nhau khi chạy lại trực tiếp.
- **Cái giá:** suýt chọn mức hạ và báo mức tăng dựa trên nhiễu (bảng A/B đầu tiên lẫn baseline
  của lượt đang điền cache).
- **Bài học:** một phép đo có đường "suy giảm êm" phải tự khai nó đã suy giảm; trước khi tin
  chênh lệch A/B, chạy lặp cùng cấu hình để biết biên nhiễu.
- **Giờ làm thế nào:** mỗi dòng report có `degraded` (cờ `mark_degraded` của retriever), meta có
  `n_degraded`, và eval cảnh báo khi > 0. So A/B trên lượt đã đủ cache, lặp ≥ 2 lần.

### Coi "VERIFIED" + validator PASS là corpus đủ chữ (09-12 → 2026-10-17)
- **Đã quyết:** corpus nạp khi `verify_status: VERIFIED` và `validate_corpus.py` PASS. Cả hai
  chỉ kiểm metadata (số hiệu, ngày, id/version); `acquire_corpus.py` lấy `pdfs[0]` trên trang
  Công báo và "kiểm" bằng đếm số Điều của chính file vừa tải.
- **Sai ở đâu:** văn bản dài in qua nhiều số Công báo. 145/2020 có hai PDF (số 1203+1204 và
  1205+1206) — chỉ phần 1 được tải, file dừng ở Điều 101 bằng dòng "(Xem tiếp theo Công báo
  số 1205 + 1206)", bước kiểm vẫn báo khớp vì nó đếm đúng phần đã tải. Cùng lớp lỗi "không ai
  đọc chữ": bảng tuổi nghỉ hưu 135/2020 dính vào Điều 9 (regex phụ lục chỉ nhận "PHỤ LỤC" hoa)
  rồi bị `[:4000]` cắt mất 1639 ký tự không một dòng log; dấu chữ ký số chen giữa điểm/khoản ở
  13 văn bản; 74/2024 và 374/2025 có chữ dạng tổ hợp (NFD) mà BM25 không khớp; 2 khoản BLLĐ
  sửa từ 2026-01-01 không có bản cũ nên hỏi `as_of` 2025 nhận lời văn 2026. Công thức in dạng
  phân số/ngoặc lớn (lương hưu, BHXH tự nguyện, ốm đau, lương làm đêm) ra text thành chuỗi phẳng
  mất vạch phân số, bị dời sang Điều khác (158 Điều 17→19, 134 Điều 5→6, 115, 59/2015), hoặc
  mất hẳn vì là ảnh (159 Điều 6–8); `clean_text` coi "dòng chỉ có số" là số trang kể cả với
  HTML, nên mẫu số "/ 60", "/ 24 ngày" của 12/2025 biến mất.
- **Cái giá:** 5 tuần index thiếu Điều 102–115 + 6 phụ lục của NĐ hướng dẫn chính của BLLĐ
  (trọng tài, đình công, hiệu lực/thay thế, danh mục công việc cho thuê lại, nơi không được
  đình công); câu tra bảng tuổi nghỉ hưu chỉ có số dàn phẳng không đọc được hàng nào.
  Manifest còn ghi sai "3 phụ lục" và "05/2015 (một phần)" vì không ai mở được Điều 114.
- **Bài học:** "đã xác minh" phải nói rõ xác minh CÁI GÌ — metadata đúng không nói gì về toàn
  văn. Kiểm nguồn phải so nội dung (theo từ) với nguồn, không đếm cấu trúc của chính nó; và
  không được có đường nào trong pipeline bỏ dữ liệu mà không log.
- **Giờ làm thế nào:** `acquire_corpus.py` lấy mọi PDF của văn bản và so theo từ
  (`word_match`); chunker nhận "Phụ lục I"/"Phụ lục: …", tách khối quá dài theo đoạn thay vì
  cắt; `clean_md` chuẩn hoá NFC + xoá dấu chữ ký số; `TestCorpusTextIntegrity` đối chiếu số Điều
  với `cau_truc` của manifest; `eval/corpus_llm_audit.py` cho model FPT đọc từng đoạn (bảng vỡ,
  câu đứt, lẫn nội dung). 3 văn bản lấy từ mirror đối chiếu nguồn thứ hai: khớp 1.000. Công thức
  sửa theo ẢNH trang Công báo (render PDF, không đoán), viết `(tử) / (mẫu)`; file sửa tay ghi
  "sửa tay" trong `cach_lay` vì `acquire_corpus.py --force` sẽ ghi đè.

### Chunk theo Điều mà bỏ mất Chương — và dán tiêu đề Chương vào điều đứng trước (→ 2026-10-17)
- **Đã quyết:** `chunk_by_dieu` cắt từ "Điều N." tới "Điều" kế tiếp, coi mỗi Điều là đơn vị
  tự đủ nghĩa; tiêu đề Chương/Mục không đi vào text lẫn metadata.
- **Sai ở đâu:** luật BHXH có hai chương song song — Chương III bắt buộc, Chương IV tự nguyện —
  với các Điều trùng tên ("Điều 54. Điều kiện hưởng lương hưu" / "Điều 73. Điều kiện hưởng
  lương hưu") mà thân bài không có chữ "bắt buộc"/"tự nguyện". Bỏ Chương thì hai đoạn không
  phân biệt được. Tệ hơn: tiêu đề nằm giữa hai Điều bị regex nuốt vào CUỐI điều trước — 168/1151
  đoạn mang tiêu đề của phần sau (điều cuối Chương III chứa "BẢO HIỂM XÃ HỘI TỰ NGUYỆN").
- **Cái giá:** soi 76 câu trượt hạng 1 (legal_qa_200): ~18 câu hỏi về BHXH bắt buộc nhận điều
  của BHXH tự nguyện, 8/12 câu gold không lọt top-8 là loại này — LLM trả lời câu bắt buộc
  bằng quy định tự nguyện, kèm trích dẫn trông hợp lệ.
- **Bài học:** đơn vị chunk đúng ngữ nghĩa vẫn cần ngữ cảnh cấu trúc bao ngoài nó; và "recall@1
  thấp" phải được mổ từng câu trượt trước khi đoán nguyên nhân (dữ liệu, gold set hay metric —
  ở đây là cả ba: 17 câu nhiều điều khoản không bao giờ đạt hạng 1 theo cách tính).
- **Giờ làm thế nào:** chunker gắn "Chương … — Mục …" vào đầu mọi đoạn (kể cả `_versions/`) +
  metadata `chuong`/`muc`, cắt tiêu đề khỏi điều trước; tiêu đề phải VIẾT HOA để không nhầm câu
  dẫn chiếu. Không rerank: context_gold 0.940 → 0.990, recall@1 0.591 → 0.683, recall@8 0.935 →
  0.989. Eval thêm `recall_at_1_single`; gold set có `acceptable_clauses` (validate_gold kiểm).

### Tính lại số trên tập con ngoài harness, report không ghi đo trên index nào (09-23 → 10-03)
- **Đã làm:** report `eval_e2e.json` có accuracy 0.739 → 0.910 (199 câu). README lại ghi
  0.763 → 0.935, tính tay trên 169 câu cả hai arm đều gọi được Gemini; faithfulness cũng
  lệch report ở số thứ ba. Report không ghi provider/số chunk; README ghi "1.146 chunk"
  dù index đã là 1.151 từ 09-19.
- **Sai ở đâu:** một phép đo có hai bộ số, cả hai đều "có file đứng sau" (xem mục
  "Công bố số không có file kết quả" bên dưới) nhưng chỉ một bộ do harness sinh ra. Khi
  được hỏi bộ nào là của lần chạy mới nhất, không ai trả lời được bằng chính report.
- **Cái giá:** CV suýt mang số tập con mà không ghi điều kiện; phải đối chiếu lại toàn bảng.
- **Bài học:** README chỉ trích nguyên `summary` của report. Muốn một cách tính khác thì
  đưa nó vào harness để report sinh ra, không tính tay. Report phải tự nói nó đo trên
  index nào — suy luận từ ngày chạy không phải bằng chứng.
- **Giờ làm thế nào:** README theo `summary.overall` (0.739 → 0.910);
  `test_readme_eval_table_quotes_the_report_verbatim` chặn lệch; `meta.index`
  (provider/collection/model/số chunk, cùng chuỗi trace Langfuse) + `meta.git_sha` trong report.

### Dựng sản phẩm trên corpus không kiểm chứng được (07-29 → 09-11)
- **Đã quyết:** đổi sang miền ngân hàng với 6 văn bản tự tóm lược, `manifest.json` trỏ URL
  sbv.gov.vn bịa ra.
- **Sai ở đâu:** không phải toàn văn chính thức, không nguồn thật. Corpus 36 chunk quá nhỏ —
  benchmark mọi chiến lược đều hit_rate 1.0, không phân biệt được gì.
- **Cái giá:** bỏ toàn bộ corpus, gold set 25 câu, tiêu chí compliance; pivot sang lao động/BHXH.
- **Bài học:** với RAG pháp lý, corpus là sản phẩm. Nguồn phải là toàn văn chính thức, truy
  vết được, trước khi viết dòng code nào quanh nó.
- **Giờ làm thế nào:** frontmatter bắt buộc (`so_hieu`, `ngay_hieu_luc`…);
  `TestCriteriaDataIntegrity` chặn tiêu chí trỏ văn bản không có trong corpus.

### Công bố số không có file kết quả đứng sau (09-09)
- **Đã làm:** README ghi bảng benchmark (BM25 84% … Hybrid+Rerank 100%), "99.9% uptime",
  "& CI" — không khớp output script nào, và lúc đó chưa có CI.
- **Bài học:** mỗi con số công bố phải trỏ được tới một file trong `reports/` sinh ra bởi
  một lệnh chạy lại được. Không có file thì không ghi số.
- **Giờ làm thế nào:** số trong CLAUDE.md/README kèm ngày đo; CI gate so với
  `reports/eval_baseline.json`.

### Gold set quá dễ để đo được cải tiến
- **Đã làm:** gold set ngân hàng 25 câu (1.0 mọi chiến lược); bộ temporal 30 câu bão hoà ở 1.000.
- **Sai ở đâu:** bộ đo không bao giờ fail thì không đo được gì.
- **Bài học:** gold set phải có câu hệ thống hiện tại trả lời *sai*. Câu do Claude soạn cần
  người duyệt (`reviewed: false`) trước khi coi là chuẩn.
- **Giờ làm thế nào:** `hard_questions.json`, `legal_qa_200.json`; cỡ mẫu tính từ pilot thật.

## Vận hành / xử lý sự cố

### Bake-off LLM giữ cooldown của production, và tin rằng dừng shell là dừng tiến trình (Claude, 2026-10-19)
- **Đã làm:** so 4 model bằng cách chạy eval với `FPT_MODELS=<một model>` — không dự phòng — trong thư mục
  chung; khi phát hiện lỗi thì dừng lượt chạy bằng TaskStop rồi chạy lại.
- **Sai ở đâu:** (1) vòng xoay production cooldown model 120s sau một lỗi tạm thời; có một model thì mọi câu
  sau rơi về trích nguyên văn ngay lập tức — DeepSeek: một lần FPT ngắt kết nối ⇒ 189/208 câu trích nguyên văn,
  "xong" sau 2 phút, accuracy 0.764 trông như model kém. (2) TaskStop dừng shell bọc ngoài, vòng lặp bash bên
  trong mồ côi và chạy tiếp bản cũ, ghi đè `GLM-5.2_r1.json`, `gpt-oss-120b_r1.json` mà vòng mới (bỏ qua file đã
  có) suýt nhận làm kết quả. (3) Mỗi lượt là một tiến trình mới nạp code từ thư mục chung, trong lúc một phiên
  khác đang sửa `retriever.py`/`legal_graph.py`.
- **Cái giá:** gần 1 giờ chạy phải bỏ; suýt kết luận "DeepSeek kém" từ một lỗi của thước đo.
- **Bài học:** thước đo so model phải tách lỗi hạ tầng khỏi chất lượng model; sau khi dừng việc nền phải kiểm
  bằng danh sách tiến trình, không tin vào thông báo "đã dừng"; đo dài thì chạy trên bản code đóng băng.
- **Giờ làm thế nào:** wrapper bake-off đặt cooldown 0, thử lại cùng model tối đa 3 lần cho lỗi tạm thời, ghi
  số lần thử lại/thất bại thành chỉ số ổn định; chạy từ bản sao `src/`+`eval/` ngoài thư mục chung; mỗi kết quả
  kèm `.stats.json` — file thiếu nó là của vòng cũ.

### Gọi lỗi là "chập chờn" thay vì tìm nguyên nhân; sửa theo triệu chứng thay vì cơ chế (Claude, 2026-10-18)
- **Đã làm:** chẩn đoán đúng cơ chế của `lh_m05b` (BLUF + suy luận tắt ⇒ chốt đáp án trước khi xét quy
  định nào áp dụng) nhưng gắn lượt phân tích cho triệu chứng — câu Có/Không (`_YES_NO_RE`). `g3_cv06` sai ở
  hai lượt eval thì ghi vào README/PR "lỗi chập chờn, có từ trước" rồi đề nghị merge.
- **Sai ở đâu:** cơ chế không riêng câu Có/Không. `g3_cv06` ("vợ sinh con thứ hai (sinh thường…) … bao
  nhiêu ngày?") khớp tình tiết với điểm a (05 ngày), bỏ trường hợp riêng ở điểm c (10 ngày, quy định
  07/2026) — 2/12 lần, đoạn đúng ở hạng 1. "Chập chờn" là tần suất, không phải nguyên nhân: FPT không tất
  định chỉ giải thích vì sao lỗi không lặp lại MỌI lần.
- **Cái giá:** suýt merge với một lỗi sai-có-trích-dẫn đã thấy hai lần; người dùng phải yêu cầu tìm nguyên
  nhân. Mở rộng lượt phân tích lần đầu còn sinh lỗi mới: phân tích được nối vào kèm "kết luận theo phân tích
  này", nên khi điều luật gốc không được truy hồi (`g2_b031`, Điều 98 hạng 28) nó suy "20 năm" từ quy định
  chuyển tiếp của trường hợp khác và câu trả lời sai có thẩm quyền hơn.
- **Bài học:** lỗi thật gặp từ 2 lần trở lên không được gán cho dao động — tái hiện N lần, xem ngữ cảnh, gọi
  tên cơ chế, rồi tìm mọi lớp câu hỏi cùng cơ chế. Một bước được nối vào prompt như "căn cứ" phải mang cùng
  ràng buộc an toàn với prompt chính (rule 8: thiếu căn cứ thì không nêu con số).
- **Giờ làm thế nào:** lượt phân tích chạy cho Có/Không HOẶC `_is_complex_query` (76/208); prompt phân tích:
  trường hợp riêng ưu tiên hơn quy định chung, không có quy định cho đúng trường hợp thì ghi "không có",
  tối đa ~10 dòng. Đo lặp: `g3_cv06` 12/12, `lh_m03` (DeepSeek) 4/4, `g2_b031` hết khẳng định "20 năm" (6/6
  trả lời "chưa tìm thấy" — đúng khi thiếu căn cứ; muốn đúng hẳn phải sửa truy hồi).

### Đổi model embedding ở local mà không đổi Qdrant, tin vào check số chiều (2026-10-17)
- **Đã làm:** theo `gemini.md`, re-embed Chroma local sang `gemini-embedding-2` và đổi default
  `EMBEDDING_MODEL` trong `config.py`, `.env.example`, `render.yaml` — nhưng không migrate
  Qdrant (nơi production và CI đọc).
- **Sai ở đâu:** check lúc mở collection Qdrant chỉ so số chiều, mà `001` và `2` đều 3072 →
  lệch model không báo lỗi. Đo: cùng một chunk, vector Qdrant có cosine 1.0 với `001` và
  0.02 với `2`. Đổi env Render theo `render.yaml` mới = dense trả rác, `/health` vẫn xanh.
  `restore_chroma_from_qdrant.py` lúc này cũng ghi vector sai model về local.
- **Cái giá:** chưa thành sự cố — production vẫn pin `001` qua env dashboard. Bắt được khi
  soát env Render trước lúc đẩy FPT.
- **Bài học:** model embedding là thuộc tính của *dữ liệu đã lưu*, không phải của code. Đổi
  model = đổi mọi kho vector cùng lúc. Và check "cùng số chiều" không chứng minh cùng model.
- **Giờ làm thế nào:** CI + `render.yaml` pin `gemini-embedding-001` tới khi migrate Qdrant
  (Chroma → collection mới, đổi env Render + bỏ pin CI trong một lần). *Chưa có nhãn model
  trên Qdrant để check theo tên.*

### Verify bản sửa trên Chroma local, báo xong cho pd0r chạy Qdrant (2026-10-03)
- **Đã làm (Claude):** sửa tab "Văn bản đã lập chỉ mục" (mục ngay dưới), chạy thử trên index
  local (Chroma) thấy 19 văn bản, báo "tab hiện 19 văn bản" rồi push.
- **Sai ở đâu:** pd0r đọc Qdrant, và đường đọc Qdrant (`fetch_all_chunks`) bỏ `doc_id` vì
  llama-index ghi đè nó thành chuỗi `"None"` — doc_id thật nằm trong `_node_content`. Danh
  sách rơi về gom theo title: 14 văn bản, gộp đúng các cặp cũ/mới cùng tên (Luật BHXH
  2014+2024, Luật Việc làm 2013+2025, lương tối thiểu 2024+2025) mà `as_of_date` tồn tại để
  phân biệt. Đã có sẵn bài học cùng dạng ("Chọn embedding chỉ dựa trên A/B local").
- **Cái giá:** một lần deploy hiện số sai lên production; người dùng phải tự phát hiện. Cùng
  lỗi gốc làm BM25 node trên Qdrant thiếu `doc_id` trong khi dense hit có — có từ lúc
  chuyển sang Qdrant, không ai thấy.
- **Bài học:** hai provider = hai đường đọc; "đã verify" chỉ đúng cho đường đã chạy. Kiểm
  bằng đúng provider production trước khi báo xong, và nói rõ đã kiểm trên provider nào.
- **Giờ làm thế nào:** `_parse_qdrant_payload` (dùng chung cho `fetch_all_chunks` và
  `direct_query`, trước là hai bản chép) lấy lại doc_id từ `_node_content`; test
  `test_qdrant_chunks_keep_real_doc_id`; đã chạy trên Qdrant thật: 19 văn bản, số chunk
  khớp Chroma.

### Coi "mở được collection" là "khởi tạo xong" (→ 2026-10-02)
- **Đã làm:** sau sự cố 2026-09-21 (xem "Thiết kế hỏng im lặng"), `ensure_rag_initialized`
  trả 503 khi init *ném lỗi*, và `/health` báo đỏ khi collection rỗng. `_init_rag_sync` đếm
  chunk, log ra, rồi chạy tiếp dù số đó là 0. Tab "Văn bản đã lập chỉ mục" đọc registry
  upload trong RAM, không đọc index.
- **Sai ở đâu:** chỉ chặn hỏng-kiểu-exception. Collection rỗng mở được bình thường nên init
  "thành công", mọi câu hỏi nhận HTTP 200 + lời từ chối "ngoài phạm vi" — đúng kiểu hỏng
  09-21 đã sửa, qua cửa khác. Health đỏ nhưng không ai nhìn health khi đang chat. Tab văn
  bản luôn 0 nên con số 0 lúc index rỗng thật cũng không báo động gì.
- **Cái giá:** `pd0r` (thiếu `VECTOR_STORE_PROVIDER` → Chroma rỗng trong container) trả lời
  sai sáng 2026-10-02 mà không có dấu hiệu nào trên đường người dùng đi.
- **Bài học:** điều kiện "sẵn sàng phục vụ" phải kiểm ngay trên đường phục vụ, không chỉ ở
  endpoint giám sát. Và một chỉ số luôn sai (tab luôn 0) còn tệ hơn không có — nó dạy mọi
  người bỏ qua đúng con số cần báo động.
- **Giờ làm thế nào:** `_init_rag_sync` ném `EmptyCollection` khi 0 chunk → 503 cho REST,
  WS, upload, reload, `/documents`; danh sách văn bản gom từ node của chính index
  (`set_indexed_documents`), UI hiện lỗi thay vì "Chưa có văn bản nào" khi 503.

### Kiểm nhầm service Render rồi kết luận "không phải Render" (2026-10-02)
- **Đã làm (Claude):** người dùng báo DocuMind trên Render không trả lời (collection rỗng).
  Claude lấy URL backend từ `frontend/.env.example` — một deploy cũ, không phải `pd0r` — thấy
  khoẻ, rồi đọc các trace `chroma/documind_legal/…/0` mang nhãn `development` là "máy dev,
  không phải Render".
- **Sai ở đâu:** đoán danh tính service từ một file ví dụ thay vì hỏi/liệt kê — lúc đó còn
  nhiều deploy cũ chạy song song (nay đã xoá hết). Service thật `pd0r` tạo tay, không qua
  Blueprint nên thiếu `VECTOR_STORE_PROVIDER` và `ENVIRONMENT`: chạy Chroma rỗng và gắn nhãn
  `development` — tức nhãn "development" chính là *triệu chứng*, bị đọc thành *bằng chứng
  ngoại phạm*.
- **Cái giá:** một vòng chẩn đoán sai, người dùng phải tự chỉ URL; khi đã đúng service, WS từ
  chính UI vẫn bị 403 (origin same-domain không có trong `ALLOWED_ORIGINS`), UI lặng lẽ lùi
  về REST, mất stream.
- **Bài học:** xác định *đang đo cái gì* trước khi đo: hỏi URL hoặc `render services`. Nhãn
  sinh từ giá trị mặc định (environment, provider) không chứng minh nơi chạy — mặc định chính
  là thứ lộ ra khi cấu hình thiếu.
- **Giờ làm thế nào:** repo chỉ còn một link deploy (`pd0r`, ghi ở CLAUDE.md/README);
  `.env.example` không còn URL cụ thể; `_ws_origin_allowed` nhận origin trùng `Host`.

### Gửi trace kiểu bắn-rồi-quên: thread daemon, không kiểm mã HTTP (→ 2026-09-30)
- **Đã làm:** `_send_batch` POST lên Langfuse trong thread daemon, không đọc response,
  exception chỉ `logger.debug` — "quan sát không được làm hỏng luồng chính".
- **Sai ở đâu:** không làm hỏng luồng chính ≠ được hỏng im lặng. Thread daemon bị giết khi
  process thoát; `requests` không ném với 4xx/5xx nên response lỗi coi như gửi thành công.
- **Cái giá:** đo 2026-09-30: script gửi rồi thoát ngay → 3/3 trace không tới Langfuse (mọi
  script eval/smoke mất trace cuối); secret sai → Langfuse trả 401 mà log rỗng — key hỏng trên
  Render sẽ làm mất MỌI trace, không ai biết.
- **Bài học:** "best-effort" vẫn phải để lại dấu vết khi thất bại; và một việc I/O chạy nền
  cần được chờ lúc thoát, có trần — không phải bị giết, cũng không phải chờ vô hạn.
- **Giờ làm thế nào:** `_deliver` kiểm `resp.ok`, gửi lại 429/5xx/lỗi mạng (0,5s rồi 2s),
  4xx thì bỏ; batch bị bỏ → WARNING kèm lý do. Thread daemon + `atexit` `_flush_on_exit` chờ
  tổng tối đa 5s rồi log số batch còn dở. Test: `tests/test_rag.py::TestLangfuseTracing`
  (process con thoát ngay; gửi treo 30s → thoát <1s).

### Trace không cho biết nó đến từ đâu (→ 2026-09-30)
- **Đã làm:** tắt gửi trace trong test bằng fixture opt-in `no_network` (5/≈40 file dùng);
  trace gốc chỉ ghi câu hỏi + câu trả lời, không ghi mốc `as_of` hệ thống đã dùng và vì sao.
- **Sai ở đâu:** key Langfuse thật nằm trong `.env` máy dev, fixture autouse không xoá nó →
  đo 2026-09-30: mỗi lượt pytest đẩy 23 batch trace giả (key Gemini giả) lên Langfuse, cùng
  tag `env:development` với trace thật. Còn trace e2e (gold set gán sẵn `as_of_date`
  2024-02-01…) trông y như bug "hệ thống tự chọn sai ngày" — không có gì trên trace phân biệt.
- **Cái giá:** một vòng điều tra (xuất CSV Langfuse, lập giả thuyết) cho một mốc ngày là dữ
  liệu test; bộ đếm lỗi trên Langfuse trộn lỗi của test với lỗi thật.
- **Bài học:** cách ly khỏi dịch vụ ngoài phải là mặc định (autouse), không phải thứ test tự
  nhớ bật. Và trace phải ghi *quyết định kèm nguồn gốc* của nó, không chỉ "bước đã chạy".
- **Giờ làm thế nào:** `conftest.py::patch_settings` xoá key Langfuse/LangSmith cho mọi test
  (đo lại: 0 request); trace gốc có tag `as_of:<ngày>` + `as_of_src:request|today`
  (`tests/test_trace_as_of_tags.py`). Rộng hơn: mọi rẽ nhánh ghi kèm lý do — router
  (`route:`), từng chunk truy hồi, đoạn bị lọc hiệu lực, cách compliance khớp tiêu chí, `[n]`
  trỏ về điều nào; env/release/index trên trace (`tests/test_trace_decisions.py`).

### Chữa event loop bị chặn theo từng lời gọi, không theo cả handler (09-23 → 09-27)
- **Đã làm:** khi đo được 1 luồng WS treo kéo theo request REST khác, chỉ đẩy phần stream
  Gemini (`stream_answer`) và embed câu hỏi sang thread — đúng hai chỗ vừa gây sự cố.
- **Sai ở đâu:** cùng handler `websocket_stream` vẫn gọi đồng bộ `_restore_diacritics`,
  `_contextualize_query` (Gemini, timeout 20s × vài cặp key/model) và
  `retrieve_direct_chroma` (embed + vector store). Sửa triệu chứng, không soát cả handler.
- **Cái giá:** với 1 uvicorn worker, một câu hỏi không dấu hoặc câu hỏi nối tiếp lúc Gemini
  chậm vẫn đứng hình cả process, kể cả `/health` — Render restart container.
- **Bài học:** "không chặn event loop" là thuộc tính của *cả handler async*, phải soát mọi
  lời gọi đồng bộ trong nó, không chỉ lời gọi vừa bị bắt quả tang.
- **Giờ làm thế nào:** mọi lời gọi đồng bộ có I/O mạng trong handler async đi qua
  `asyncio.to_thread`; `tests/test_event_loop.py` đo `/health` < 200ms trong lúc hàm đồng bộ
  đang ngủ, cho cả WS lẫn `/upload`.

### Mở ChromaDB bằng nhầm interpreter (2026-09-21)
- **Đã làm:** chạy script bằng Python global (chromadb 1.5.9) thay vì `.venv` (0.6.3).
- **Sai ở đâu:** bản 1.x migrate store tại chỗ, 0.6.3 không mở lại được → mọi truy vấn trả 0 chunk.
- **Bài học:** hai phiên bản thư viện ghi-dữ-liệu trên cùng máy là bẫy. Dữ liệu tốn công dựng
  phải có bản sao ở nơi khác — Qdrant đã cứu, khôi phục không cần re-embed.
- **Giờ làm thế nào:** luôn dùng `.venv`; `scripts/repair_chroma_config.py` +
  `scripts/restore_chroma_from_qdrant.py`.

### Để mặc định nguy hiểm trong script ingest
- **Đã làm:** thiếu `--manifest` thì `ingest_documents.py` quét cả thư mục, nuốt `_versions/`
  thành tài liệu độc lập.
- **Bài học:** mặc định phải là đường an toàn; đường nguy hiểm mới cần cờ.
- **Giờ làm thế nào:** cảnh báo trong CLAUDE.md. *Chưa chặn trong code.*
