# Progress

Chi tiết đầy đủ: mục "Trạng thái chi tiết" cuối file này (chuyển nguyên văn từ `AGENTS.md` 2026-12-11), và `AGENTS.md` của thư mục chung `01-ai-engineering`.

## Trạng thái (2026-12-30): harness + độ trễ (đã merge)
- REST và WebSocket chạy chung `src/agent/harness.py` (`run_turn`); route chỉ lo giao thức, phiên, trace.
- Mỗi lượt có ngân sách (`TURN_DEADLINE_S=30`, `TURN_MAX_LLM_CALLS=6`, `src/agent/budget.py`): sắp hết thì bỏ research/grade/viết lại, timeout lời gọi co theo thời gian còn lại.
- Giảm độ trễ: truy hồi chạy song song với phân tích ở lượt đầu; nhớ vector câu hỏi (trước đây embed 2 lần mỗi câu); bỏ chấm lại khi research đã đánh giá.
- Đo (máy local VN, Gemini flash-lite, reranker tắt): chữ đầu tiên p50 4,7 → 2,5 s, max 9,5 → 4,1 s (12 câu gold, seed 7; số sau đo với Qdrant, số trước với Chroma; cùng Chroma là 2,8 s). `eval/agent_budget_eval.py --sample 30` (Chroma): đúng 28/30 → 30/30 (một lần chạy, có nhiễu mô hình), p50 5,4 → 3,0 s, p95 10,3 → 5,3 s. Chưa đo trên Render.
- **Đã merge `main`, chạy trên demo 30/12.** Lúc đo, cả 4 model Gemini trả 503/504: câu trả lời 10–28 s, có câu 105 s trước khi sửa. Đã thêm giới hạn chờ: chữ đầu 10 s mỗi cặp (key, model); phân tích 3 s, research và chấm 4 s.
- Đổi hành vi trên WS: câu mơ hồ giờ có thể gọi router LLM; intent so sánh/tóm tắt/báo cáo đi đúng node như REST.

## Trạng thái (2026-12-29)
- Sửa demo chậm (8–65 s/câu). Nguyên nhân ở vòng xoay `gemini_generate`: (1) con trỏ xoay cả model nên với 1 khoá + 2 model, khoảng nửa lời gọi rơi vào `gemini-3.5-flash` (16–45 s, có lúc 504) thay vì `flash-lite`; (2) một lỗi 503 lẻ cho model nghỉ 120 s; (3) mọi cặp đang nghỉ thì báo "không có LLM" dù model đã khoẻ. Nay chỉ xoay khoá, 5xx nhanh nghỉ 15 s, hết cặp thì thử lại cặp sắp hết hạn nghỉ.
- Env Render: `GEMINI_GENERATION_MODELS` và `_COMPLEX` = `gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash`; `GEMINI_JUDGE_MODELS` = `gemini-3.5-flash-lite,gemini-3.1-flash-lite`; thêm `GOOGLE_API_KEY_2/_3`. Dự phòng `gemini-3.1-flash-lite` đo 0,7–0,8 s (prompt ngắn); 3.6/3.7/3.8-flash hôm đo gần như toàn 503/504.
- A/B 24 câu gold (arm agentic, seed 29): cũ 13/24 đúng, 10 câu "không có LLM", chậm nhất 75 s; mới 21/24, 0 câu, chậm nhất 28 s, p50 11 s (máy local). Bản cũ đo với 1 khoá, 2 tiến trình song song nên tải nặng hơn demo thật. 3 câu sai: `g2_a041`, `g3_cv07`, `g2_d009` (câu cuối do 3.1-flash-lite trả lời). Chưa đo lại đủ 208 câu.
- Đo trên demo sau deploy `f6d6411` (29/12): 3 câu cùng lúc 5–18 s, từng câu 7–17 s, WebSocket chữ đầu 6–24 s; không câu nào báo "không có LLM". Phần chậm còn lại: tối đa 4 lời gọi LLM nối tiếp (chuẩn hoá, research, chấm, viết lại), mỗi lời 0,4–9 s, rồi mới sinh câu trả lời. Đôi khi flash-lite chèn xuống dòng vào giữa JSON nên `normalize-query` không đọc được.
- `tests/test_event_loop.py` hỏng 2 test rồi treo khi chạy RIÊNG file này trên máy local (có sẵn từ `7e24066`; chạy cả bộ trên CI thì qua). Chưa sửa.
- CI job `eval` chuyển từ FPT (key 401) sang Gemini: `gemini-embedding-001`, collection Qdrant mới `documind_legal_gemini001` (1249 đoạn, fingerprint `5ce81d96ccb9`, chép từ Chroma local, verify khớp). `validate_gold` 208/208.
- Đặt lại `reports/eval_baseline.json` theo model mới, ngưỡng gate giữ nguyên. So với baseline FPT: recall@1 0,790→0,744 (thắng 10/thua 19 câu), recall@5 0,938→0,944, recall@8 0,985→0,979, MRR 0,857→0,831. Baseline FPT cũ: `git show 9ce8de7:reports/eval_baseline.json`.
- Production (Render) đã đổi env `QDRANT_COLLECTION` từ `documind_legal` (1151 đoạn, corpus cũ) sang `documind_legal_gemini001`; `/api/v1/health` báo 1249 chunks. Quay lui: đặt lại `documind_legal` rồi deploy.

## Trạng thái (2026-11-13)
- Cổng phạm vi: LLM quyết (`_normalize_query`), cosine là lớp dự phòng ở generator. Trên câu LLM trả lời được: 0 chặn nhầm, 0 lọt (55 câu bẫy + 208 gold). 45/263 lượt gọi Gemini lỗi 429/503 — khi đó chỉ còn prompt trả lời + cosine. Hết mọi LLM ⇒ báo "không có LLM", không trích nguyên văn nữa. Chưa commit, chưa đo đầu cuối (accuracy legal_qa_200) sau thay đổi.

## Trạng thái (2026-11-11)
- Nhánh đang mở: `fix/oos-fallback-model-verdict-gold` (đồng bộ origin) với 52 file thay đổi chưa commit (session khác).
- **Local dùng Gemini** từ 09/11 (FPT key 401): flash-lite, `gemini-embedding-001`, collection `documind_legal_gemini001` (1249 đoạn, fingerprint `5ce81d96ccb9`), reranker tắt.
- Đo 10/11 trên Gemini: legal_qa_200 pre_filter 0,933 (FPT 0,990), agentic 0,947; multi-hop pre_filter 0,826, agentic 0,913; p50 3,0 s / 4,3 s. 8/208 câu rơi về trích nguyên văn do 429/503.

## Bước tiếp theo
Mục đầu tiên chưa tick trong `TASKS.md` (cần key / quyết định của user).

## 2026-12-10 (đêm, nhánh night/2026-12-10)
- Gom quy tắc: mục Corpus & Compliance, Config .env, Lưu ý kỹ thuật chuyển nguyên văn sang `docs/RULES.md`; `CLAUDE.md` còn `@AGENTS.md` (bản cũ lệch, thiếu mục table_lookup/calculate). Không đổi code hành vi. Chưa rút phần "Trạng thái hiện tại" của AGENTS.md.

## 2026-12-11 (đêm, nhánh night/2026-12-10)
- Thêm `tests/test_rest_ws_parity.py` (offline, LLM + truy hồi giả; đồ thị và `stream_answer` chạy thật): REST và WS cho cùng câu trả lời + `sources` ở ca có trích dẫn và ca không trích dẫn.
- Phát hiện lệch thật: WS không qua `temporal_filter_node`, chunk hết hiệu lực do vector store trả về vẫn vào prompt/sources (REST lọc). Thực tế vector store đã lọc theo `RetrievalContext` nên chỉ là lớp thứ hai; ghi bằng test xfail strict, gỡ khi gộp WS vào LangGraph. WS cũng không chạy grade/reformulate (chưa có test).
- pytest toàn bộ: 858 passed, 3 skipped, 1 xfailed (venv dùng: `agentic/DocuMindAI/.venv`).

## 2026-12-11 (đêm) — rút AGENTS.md
- Phần "Trạng thái hiện tại" / Stack / Deploy / tích hợp QA agent chuyển nguyên văn xuống mục dưới; AGENTS.md còn điểm vào 350 → ~60 dòng. Không đổi code. Ghi chú "venv DocuMind không khả dụng" cũ: pytest chạy được bằng venv `D:\github\01-ai-engineering\agentic\DocuMindAI\.venv` (858 passed, xem trên); venv trong repo chưa kiểm lại.

## 2026-12-11 (đêm 2) — gold mở
- Thêm `scripts/fetch_open_legal_qa.py` + `tests/test_fetch_open_legal_qa.py` (2 test, offline) + `docs/corpus/open_legal_qa.md` (nguồn, licence MIT/Apache-2.0, giới hạn). Chạy thật: tải 300 + 420 dòng → 32 ứng viên answer, 402 out_of_scope, ghi ngoài repo. Chưa đo hệ thống trên chúng (không LLM/index); nhãn chưa duyệt.

## 2026-12-14 (đêm) — WS chạy intent compliance_check
- WS (`query.py`) phân loại bằng `_keyword_classify` (tất định, không LLM); nếu là `compliance_check` thì gọi `check_compliance` như `compliance_check_node`. Chỉ ✅/❌ trả thẳng (không truy hồi); `no_match`/`insufficient_info`/lỗi rơi xuống luồng RAG như cũ. Nguồn dựng bằng `graph.compliance_sources` dùng chung với node REST. Chỉ khi không có cue (`answer_mode`) — giống thứ tự `_keyword_classify`. Khác REST: WS không có router LLM nên chỉ bắt compliance bằng từ khoá. Test: `test_compliance_verdict_same_on_rest_and_ws_without_llm`. pytest toàn bộ: 863 passed, 3 skipped. Còn lại: compare/summarize/report trên WS.

## 2026-12-13 (đêm) — WS chạy vòng grade → reformulate
- `websocket_stream` giờ lặp truy hồi → `temporal_filter_node` → research (chỉ lượt đầu) → `grade_node`; không liên quan thì `reformulate_node` rồi tìm lại, tối đa `MAX_RETRIES` (=1), dùng chính các node của REST. Câu hỏi sau reformulate đi vào `stream_answer`, `block_query` giữ câu gốc (như `answer_node`). Hệ quả: WS thêm 1 lời gọi LLM (grade) mỗi câu, như REST. Test: `test_irrelevant_grade_triggers_one_reformulate_retry_on_ws`. Còn lại: intent compare/summarize/report/compliance chưa chạy ở WS. Bước UI "Đánh giá độ liên quan" chỉ phát khi chấm không liên quan (lượt thường giữ chuỗi bước cũ).
- Lỗi gốc của lệnh kiểm tra quá 1200s: stub `stream_answer` trong test thiếu kwarg `block_query` + chunk giả thiếu `.text`/`score` → handler WS lỗi, không gửi `done`, vòng `receive()` của test chờ vô hạn. Sửa stub/chunk (`test_degraded_flags.py`, `test_ws_progress.py`: giả `grade_chunks`); không đổi assert. Gotcha: test WS dùng `while True: receive()` sẽ treo nếu handler lỗi — chạy với `-o faulthandler_timeout=60`. pytest toàn bộ pass.

## 2026-12-12 (đêm) — WS lọc hiệu lực lần hai
- Đường WS (`query.py::websocket_stream`) giờ gọi `temporal_filter_node` của REST sau truy hồi, trước research: chunk hết hiệu lực không còn lọt vào prompt/sources. Gỡ xfail ở `test_expired_chunk_is_dropped_on_both_paths` (giờ pass thật). Chữ bước UI "Áp dụng tại ..." giữ nguyên. Chưa gộp hẳn WS vào LangGraph (grade/reformulate, intent khác vẫn REST-only).
- pytest toàn bộ: 861 passed, 3 skipped (venv `agentic/DocuMindAI/.venv`).

## Trạng thái chi tiết (chuyển nguyên văn từ AGENTS.md, 2026-12-11)
(Một số mục là ảnh chụp tại ngày ghi trong từng mục, có thể đã cũ.)

## Tích hợp QA agent bên ngoài (2026-11-18)
- User chọn DocuMindAI làm repo đích cho `../qa-agent-mcp` vì DocuMind nằm trong CV. Đã kết nối cục bộ qua CLI `documind` → MCP stdio → tool chỉ đọc → các module QA stdlib của DocuMind; không thay code app/gate, không cài MCP 2.x vào venv DocuMind. Xem `docs/qa-agents.md` và `../qa-agent-mcp/docs/DOCUMIND.md`.
- Đã smoke với `reports/eval_e2e_deepseek_first.json`/`reports/eval_e2e.json`: 4 câu thoái lui/4 câu sửa theo bộ chấm trên artifact lịch sử; chưa chạy eval mới, chưa xác nhận bug hiện tại. Report thiếu pytest/SHA sạch hiện tại bị chặn GO; mode e2e không được so như retrieval-only. Scope giữ full pytest; thêm yêu cầu e2e khi đổi RAG/calculator/tables/compliance. 42 test offline ở repo qa-agent-mcp qua; không phải số test DocuMind chạy lại.
- Còn lại: venv DocuMind trỏ Python 3.11 gốc không còn khả dụng; cần khôi phục trước khi chạy pytest/eval mới. Chưa nối workflow bên ngoài vào CI, chưa gửi tracker hay đổi production. Bộ QA tích hợp sẵn `src/qa/` và CI hiện có vẫn là nguồn domain logic.

**Trạng thái hiện tại:**
- **2026-11-09 — LOCAL chuyển sang Gemini toàn bộ** (FPT key trả 401 Invalid API Key từ 20:49): `.env` đặt
  `FPT_MODELS=` (rỗng), `FPT_API_KEY` comment lại (giữ giá trị), `GEMINI_GENERATION_MODELS=gemini-3.5-flash-lite,
  gemini-3.5-flash`, `GEMINI_JUDGE_MODELS=gemini-3.5-flash-lite`, `EMBEDDING_MODEL=gemini-embedding-001`,
  `CHROMA_COLLECTION=documind_legal_gemini001` (1249 đoạn, ingest 09/11, fingerprint `5ce81d96ccb9` = đúng
  nội dung index FPT), `ENABLE_RERANKER=false`. Vì sao: `gemini-3.5-flash` lúc đó 15–36 s/lời gọi (flash-lite
  0.7 s; 3.8-flash 504); reranker local `bge-reranker-v2-m3` (đã tải vào `data/hf_cache`, 2.2 GB, git-ignore)
  mất 73–120 s/câu trên CPU máy này ⇒ tắt, truy hồi = BM25 + dense + RRF, grader dùng `_COSINE_GATES` của
  gemini-embedding-001. Embedding cũ là FPT ⇒ khi FPT chết, nhánh dense tắt âm thầm (chỉ BM25) — eval không
  lộ vì `--embed-cache`. **Production (Render + Qdrant `documind_legal_fpt`) CHƯA đổi**, vẫn trỏ FPT.
  Quay lại FPT: bỏ `#` ở `FPT_API_KEY`, đặt lại `FPT_MODELS`, `EMBEDDING_MODEL=Vietnamese_Embedding`,
  `CHROMA_COLLECTION=documind_legal_fpt`, `ENABLE_RERANKER=true`.
  Đo trên Gemini 2026-11-10 (đầu cuối, so với FPT+rerank 09/11): legal_qa_200 pre_filter **0.933** (FPT 0.990),
  agentic **0.947** (+5/−2), gold trong prompt 0.986 → 0.995; multi-hop pre_filter 0.826, agentic 0.913 (+3/−1),
  gold 0.870 → 1.000. p50 đầu cuối 3.0 s (pre_filter) / 4.3 s (agentic). 8/208 câu rơi về trích nguyên văn vì
  Gemini 429 hết quota / 503 quá tải. Kém FPT ~5 điểm: flash-lite + không reranker — chưa tách được phần nào.
- Corpus lao động/BHXH: 20 văn bản tại `data/raw/lao_dong/` (+ `_versions/` cho bản sửa đổi
  cấp khoản). Index có **19** `doc_id`: `18-VBHN-VPQH` là bản hợp nhất, nạp làm nội dung của `45-2019-QH14`
  (`consolidated_from`) — `/documents` hiện 19 là đúng. Corpus ngân hàng cũ đã bỏ — `data/raw/banking_docs/` không còn tồn tại.
- ChromaDB `data/chroma_db/`: local dùng **`documind_legal_fpt`** (FPT `Vietnamese_Embedding`, 1024-dim,
  **1249 chunks**, từ 2026-10-17 — `.env` CHROMA_COLLECTION/EMBEDDING_MODEL); `documind_legal` (gemini-embedding-2,
  1247, **chưa có** bản sửa khoản hết hiệu lực bên dưới) và `documind_legal__backup_gemini-embedding-001`
  (1151, corpus cũ) còn giữ. Ingest lại 2026-10-17 sau khi bù 145/2020 Điều 102–115 + phụ lục, sửa
  bảng/công thức. 2026-10-18: khoản đi sửa một luật đã bị thay (`loai_sua: het_hieu_luc` — BLLĐ Điều 219
  khoản 1 sửa Luật BHXH 58/2014, Luật BHXH 41/2024 Điều 139 khoản 2 sửa Luật Việc làm 38/2013) tách ra
  và đóng hiệu lực cùng luật đó → 1249; vá tại chỗ cả Chroma lẫn Qdrant, đối chiếu khớp bản ingest mới.
  Qdrant Cloud (production đọc từ đây): collection **`documind_legal_fpt`** (1249 point, FPT
  `Vietnamese_Embedding` 1024-dim, migrate + verify 2026-10-18); env Render + CI đặt
  `QDRANT_COLLECTION=documind_legal_fpt`, `EMBEDDING_MODEL=Vietnamese_Embedding`. Collection cũ
  `documind_legal` (gemini-embedding-001, 1151, corpus cũ) giữ nguyên làm đường quay lui — đổi lại
  2 biến env là về bản cũ. `scripts/restore_chroma_from_qdrant.py` phải chạy với cùng cặp env đó.
  **Danh tính index = hash nội dung, không phải số chunk** (`vector_backend.corpus_fingerprint`):
  app log `Index fingerprint …`, `meta.index`/trace có đuôi hash. 2026-10-18 Qdrant = Chroma =
  `ingest_documents.py --dry-run` = `5ce81d96ccb9`. Index có khớp code không → so hash dry-run với hash
  app log, đừng suy từ git log. `.env` local KHÔNG đặt `QDRANT_COLLECTION` — chạy gì trên Qdrant từ
  máy local phải truyền `QDRANT_COLLECTION=documind_legal_fpt`, không thì rơi về `documind_legal` (3072-dim).
- `data/compliance/criteria.json`: 6 tiêu chí định lượng lao động (trần làm thêm giờ
  năm/tháng, thời gian thử việc, lương thử việc 85%, nghỉ hằng năm, lương tối thiểu vùng I).
  Mọi tiêu chí phải trích dẫn văn bản CÓ trong `data/raw/lao_dong/` — có test chặn
  (`tests/test_compliance.py::TestCriteriaDataIntegrity`).
- Gold set: `data/eval/temporal_questions.json` (30 câu, viết tay trước khi chạy hệ thống).
  Bộ 25 câu ngân hàng tiền-pivot đã archive sang `data/eval/_archive/`.
- Bộ câu khó: `data/eval/hard_questions.json` (19 câu, 6 loại: ghép nhiều điều khoản, ngày
  giao thời, ngoài phạm vi, tiền đề sai, tình huống tuân thủ, tra bảng). Codex soạn từ
  nguyên văn corpus, `reviewed: false` — **cần người duyệt**. Bộ 30 câu temporal đã bão hoà
  (1.000), dùng bộ này để đo cải tiến:
  `python eval/temporal_eval.py --gold data/eval/hard_questions.json --output reports/hard_eval.json`
- **Gold set chính: `data/eval/legal_qa_200.json` (208 câu)** = 30 temporal + 19 hard + 150 câu
  Codex soạn (`g2_*`, `reviewed: false`) + 9 câu `g3_cv*` (2026-10-18, `clause_version`, `reviewed: false`):
  corpus chỉ có 6 khoản nhiều phiên bản (12 phiên bản) mà gold cũ phủ 4 — giờ phủ đủ 12, có cặp cùng câu
  hỏi ở hai thời điểm. Phiên bản theo văn bản (357 chunk, 9 văn bản bị thay) là phần dày của corpus.
  Câu Có/Không có thể khai `expect_verdict: "có"|"không"` — câu trả lời phải MỞ ĐẦU bằng kết luận đó (chấm
  chuỗi không bắt được "**Có** … phải đủ 20 năm"); mới có `lh_b02a/b02b`. Kiểm tra với index thật:
  `python eval/validate_gold.py data/eval/legal_qa_200.json`. Metric: recall@1/3/5/8, MRR,
  faithfulness (`--judge <arms>`), p50/p95; `--mlflow <run>` log vào MLflow (`mlflow.db`, gitignored);
  `--embed-cache` chỉ dùng cho CI (latency khi đó không phải số thật). Kết quả: README mục Đánh giá —
  chỉ trích nguyên `summary` của report, không tính tay trên tập con (test chặn); report ghi
  `meta.index` (provider/collection/model/số chunk/hash nội dung) + `meta.git_sha`.
  `context_gold` = gold trong danh sách truy hồi; `llm_context_gold` = gold trong đúng các đoạn vào prompt
  (`generator._budget`, ngân sách 24.000 ký tự) — hai số lệch nhau khi đoạn cuối danh sách bị cắt.
- Bộ multi-hop `data/eval/multihop_questions.json` (23 câu, 2026-10-19, Codex soạn, `reviewed: false`): mỗi câu cần
  đoạn dẫn chiếu A + điều được dẫn tới B (`source_clauses: [A, B]`, `temporal_kind: multi_hop`); ứng viên là mẫu
  ngẫu nhiên seed 7 trong 738 cặp "Điều N của <Luật…>" ghi đích danh, đọc tay — dạng extractor bắt tốt, nên bộ
  này thuận lợi cho đồ thị. Không chứa lh_b02a/g2_b031/g2_b033 (đã dùng để chọn cách xếp hạng).
- Nguyên liệu câu hỏi tổng hợp (CHƯA DUYỆT, không phải gold): `data/eval/synthetic/doc2query_questions.jsonl` —
  4.992 câu đời thường FPT sinh cho 1.249 đoạn (2026-10-18), mỗi dòng mang `text_sha1` của đoạn để biết dòng nào cũ.
  Sinh tiếp cho đoạn mới/đổi: `python scripts/generate_doc2query.py`. Xem README trong thư mục trước khi dùng.
- CI: `.github/workflows/ci.yml` — pytest + retrieval eval trên Qdrant `documind_legal_gemini001`, gate bằng
  `eval/ci_gate.py` so với `reports/eval_baseline.json` (FAIL cả khi report có câu đo thiếu nhánh dense —
  `meta.n_degraded`). Reranker TẮT trong CI như production.
  Cần secrets `GOOGLE_API_KEY` (`_2`, `_3`), `QDRANT_URL`, `QDRANT_API_KEY`.
- **Chroma Cloud** (database `DocuMind`, biến `CHROMA_CLOUD_*`): chỉ là bản sao để xem dashboard
  và so provider — app KHÔNG đọc từ đó. Đồng bộ: `python scripts/copy_chroma_to_cloud.py`; so
  sánh: `python eval/provider_bench.py` (kết quả README mục Đánh giá). Gọi qua REST
  (`src/rag/chroma_cloud.py`) vì `chromadb` 0.6.3 không tương thích server Cloud 1.x.
- **Reranker local đang KHÔNG chạy** (2026-09-23): Windows Smart App Control chặn DLL `pyarrow`
  → `sentence_transformers` không import được → retriever log "Reranker unavailable" và bỏ qua.
  Report nào ghi rerank phải xem `meta.reranker_active`, không tin `ENABLE_RERANKER`.
  torch/sentence-transformers/transformers **không** còn trong `requirements.txt` (2026-09-27,
  image production không cài ~1.3GB này) — muốn chạy reranker: `pip install -r requirements-rerank.txt`.
- **Cổng phạm vi do LLM quyết (2026-11-13)** — `graph._normalize_query`: MỘT lời gọi (judge rồi generation models,
  timeout 12 s, tên `normalize-query`) trả `{query, scope}`; regex chỉ còn lời chào/cảm ơn/tạm biệt nguyên câu.
  `scope` ngoài phạm vi/giao tiếp ⇒ trả lời soạn sẵn, không truy hồi (REST `router_node`, WS `done.kind`). LLM hỏng ⇒
  `scope=None`, đi tiếp; generator chặn cosine < HOPELESS trước LLM trên mọi đường. Hết mọi LLM ⇒ KHÔNG trả lời:
  báo "hệ thống không kết nối được LLM" (`used_llm=llm_unavailable`, cờ degraded `llm_unavailable`; UI hiện như lỗi) —
  đã bỏ đường trích nguyên văn (`extractive_fallback`) theo yêu cầu user 13/11. Đo `python eval/scope_eval.py --pace 3` (Gemini flash-lite, `reports/scope_eval*.json`):
  trên câu LLM trả lời được — 55 câu bẫy 54/54, gold 164/164 (0 chặn nhầm, 0 lọt); regex cũ bắt 2/25 + 0/9 câu ngoài
  phạm vi, chặn nhầm 4/20. Nhưng 45/263 lượt gọi `llm_failed` (429/503 Gemini free tier, thành chuỗi) ⇒ lúc đó chỉ
  còn prompt trả lời + cosine. Lượt đầu có dấu giờ tốn thêm 1 lời gọi (p50 2,2 s, p95 6,3 s).
- **QA agents + MCP server (2026-11-10)** — `src/qa/`, `src/mcp_server.py`, tài liệu `docs/qa-agents.md`: regression
  scope (đồ thị import + tên file dữ liệu + văn bản → câu gold, chạy lại bằng `temporal_eval.py --ids`), phân tích defect
  theo tầng hỏng (oos_leak/stale_law/wrong_verdict = critical), release scorecard GO/NO-GO (dùng ngưỡng `ci_gate`),
  sinh test case bằng LLM + kiểm hallucination tất định + hàng đợi người duyệt (`data/qa/review_queue.jsonl`), adapter
  Jira/GitLab/GitHub/TestRail (thiếu credential = dry-run; **chưa thử instance thật**). MCP đăng ký ở `.mcp.json` và
  `.kiro/settings/mcp.json`. `mcp==1.12.4` ở requirements-dev — bản mới hơn kéo starlette 1.x, vỡ pin FastAPI;
  `src/mcp_server.py` không được có `from __future__ import annotations`. CI job `eval` comment scorecard lên PR.
- **Intent `table_lookup` + `calculate` (2026-11-16)** — hai intent cuối trong bộ 5 khuôn trả lời (`src/agent/intents.py`,
  `ANSWER_MODES`), chạy ở cả REST (router fast path "cue") và WS (`answer_mode = cue_intent`).
  (1) **`table_lookup`**: `src/rag/tables.py` trích bảng số liệu từ nguyên văn corpus lúc ingest → `data/tables/tables.json`
  (2 bảng × 3 bản: lương tối thiểu 74/2024 + 293/2025, tuổi nghỉ hưu 135/2020; dựng bằng `python scripts/build_tables.py`,
  `--check` so với corpus; Dockerfile COPY thư mục). Hỏi một ô (vùng/năm cho lương, giới/năm cho tuổi) → khối "Bảng đã xác
  minh" chèn vào prompt kèm số hiệu + hiệu lực, chỉ dẫn bắt buộc lấy số nguyên văn (`generator._table_block`). Ba cổng thà bỏ
  còn hơn trích nhầm: câu nêu số hiệu văn bản ⇒ không khối (RAG lấy đúng bản); năm ghi rõ phải có một phiên bản phủ TRỌN năm;
  câu nghỉ hưu sớm/muộn (nặng nhọc, chuyên môn cao) ⇒ không khối. Năm chỉ tính khi gắn với "nghỉ hưu" (năm của văn bản không
  tính), "năm nay/hiện nay" dùng năm tra cứu.
  (2) **`calculate`**: `src/rag/calculator.py` — công thức viết tay theo nguyên văn (trợ cấp thôi việc Điều 46, mất việc Điều 47,
  thất nghiệp 60% + trần 5× lương tối thiểu vùng, lương thử việc 85%), LLM CHỈ chép số từ câu hỏi thành JSON (`extract-calc-facts`,
  kiểm kiểu/biên độ), số học bằng `Decimal` ROUND_HALF_UP, làm tròn tháng lẻ theo NĐ 145/2020 Đ8.3.c, phiên bản luật theo
  `as_of_date`; thiếu dữ kiện ⇒ khối chỉ có công thức + hỏi lại; LLM hỏng ⇒ bỏ khối, cờ `calculate_failed`. Tốn thêm một lời gọi
  LLM nên cue đòi câu nêu SỐ TIỀN cụ thể (`calculator.cue`).
  Đo cue trên gold (2026-11-16): trước khi siết, `calculate` bắt 16 câu chỉ 1 đúng, `table_lookup` chèn số sai vào 2 câu + tuổi
  hưu vào 9 câu không hỏi tuổi (LESSONS 2026-11-16); sau siết `calculate` 1/1, `table_lookup` 20 câu toàn lương/đúng tuổi
  (1 câu `g2_b034` hỏi % nhưng có kèm tuổi), multihop/graphrag 0 nhãn. Khối bảng chèn theo `parse_query` chứ không theo nhãn.
  (3) **Nguồn của khối** (đo app local 2026-11-16): số của khối đến từ registry, Gemini có lượt trả lời đúng mà không trích [N]
  (có lượt chép nguyên tiêu đề khối vào ngoặc) ⇒ `sources=[]`. Hai lần siết prompt không chặn được ở temperature 0 → sửa bằng
  code: `generator._rewrite_verified_brackets`/`_rewrite_verified_stream` đổi ngoặc chứa số hiệu đoạn đã truy hồi thành `[N]`
  (không khớp thì bỏ ngoặc giữ chữ), `_merge_verified` nối thẻ `verified` (index âm, từ `tables.source`/`calculator.sources`)
  sau `_cited_sources`, khử trùng theo số hiệu; WS/answer_node_async ghi nhận qua contextvar (`start/recorded/reset_verified_sources`),
  UI gắn nhãn "Số liệu đã xác minh". (4) Khối dựng từ câu GỐC (`block_query`, graph truyền `original_query`): sau
  "Tìm lại với truy vấn khác", truy vấn mất dữ kiện ("đóng BHTN 5 năm") ⇒ khối ra "thiếu dữ kiện" dù người dùng đã nêu.
- Test suite: 859 passed (đo 2026-11-16; conftest ghim cả `fpt_models` về default). Test không gửi trace ra Langfuse/LangSmith
  (`conftest.py::patch_settings` xoá key).

**Stack:**
- Backend: FastAPI + LangGraph agent + vector store qua `VECTOR_STORE_PROVIDER`
  (`chroma` mặc định local, hoặc `qdrant` cho Qdrant Cloud — xem `src/rag/vector_backend.py`)
- Embedding: local `Vietnamese_Embedding` (1024-dim) qua FPT `/v1/embeddings` (từ 2026-10-17; production còn
  ghim `gemini-embedding-001`) — **không nạp model nào vào RAM**. Ngưỡng cosine grader theo model
  (`grader._COSINE_GATES`): model chưa đo thì luôn hỏi judge. Model đọc từ `EMBEDDING_MODEL`, không hard-code. Lịch sử: chạy
  model local `AITeamVN/Vietnamese_Embedding` (1024-dim) tới 2026-09-19; `gemini-embedding-001` tới 2026-10.
- Retriever: Hybrid BM25 + dense vector + RRF fusion + cross-encoder reranker
  (`bge-reranker-v2-m3` qua FPT `/v1/rerank` khi có FPT_API_KEY, 10 ứng viên — `_RERANK_POOL`; không key thì
  local). Sau fusion,
  `_apply_query_priors` (retriever.py) hạ 3 bậc đoạn thuộc chương/văn bản BHXH tự nguyện khi câu
  hỏi không nói "tự nguyện", và đoạn phụ lục khi câu hỏi không hỏi danh mục/biểu mẫu/năm sinh/địa
  bàn — chỉ đổi thứ tự, không đổi điểm. Đo 2026-10-17 (legal_qa_200, recall@1 câu một điều):
  FPT embedding 0.828 → luật 0.834 → + rerank pool 10 **0.882** (`reports/temporal_eval_vnembed_rerank10.json`,
  rerank API p50 250ms); Gemini-2 0.72 → 0.78 với luật. Đọc theo cặp, không theo tỷ lệ (n=169, CI95 ±0.05):
  rerank thắng 13/thua 5 ở hạng 1 (p≈0.10), không tăng top-8 → production TẮT rerank. Eval đầu cuối
  2026-10-18 (`reports/e2e_k_rerank.json`, k = số đoạn vào LLM ∈ {3,5,8} × rerank) giữ quyết định đó:
  k=8 không rerank accuracy 0.950 (lúc đó câu < 150 ký tự thực ra chỉ nhận 5 đoạn — xem dưới); rerank ở k=8 thắng 3/thua 1 câu — trong mức
  dao động 2–3 câu giữa hai lượt cùng cấu hình (FPT temperature 0 vẫn không tất định) — mà p95 +0.7s và
  /v1/rerank 429 khi tải (chung hạn mức key với LLM). k mới là đòn bẩy: k=8 so k=3 thắng 9/thua 2.
  Faithfulness judge ≈0.99 ở cả 6 cấu hình và cho 1.0 cả câu sai bám đúng một đoạn đã hết hiệu lực →
  chưa dùng làm thước đo an toàn được; chấm chuỗi cũng báo sai câu đúng. Đo lại sau chunk H1 + gold đã duyệt
  (`reports/retrieval_experiments_2026-10-18.json`): rerank r@1 câu một điều 0.860 → 0.899 nhưng r@8 câu một điều 0.989 → 0.983,
  +0.76 s, 29/199 câu vẫn 429 ở 50 lượt/phút — vẫn TẮT (LLM nhận đủ 8 đoạn nên thứ tự trong top-8 ít đổi câu trả
  lời). doc2query (FPT sinh 4 câu hỏi/đoạn, nhánh RRF thứ ba) đã thử và LOẠI: cứu 4–7/29 câu người duyệt xác nhận
  truy hồi sai nhưng r@1 0.860 → 0.788, độ phủ câu nhiều điều 0.969 → 0.938. Hiệu chỉnh cả hai bằng người
  chấm: bảng duyệt https://claude.ai/artifact/GwULtyAAPsxS5LewLzjcdn (36 câu trượt hạng 1 + 30 câu trả
  lời k=8; nhãn ở collection `reviews` của artifact, Codex đọc bằng ArtifactData). Lượt đầu (32/36 `gold_sai`)
  chấm trên văn bản bị trang cắt ở 700–900 ký tự → bỏ. Lượt duyệt lại trên toàn văn (2026-10-18, 36/36): truy hồi
  sai 26, nhiều điều đều đúng 5, diễn đạt xa 3, gold sai 2 → đã áp vào `legal_qa_200.json` (`acceptable_clauses`,
  sửa g2_b033/g2_b036, mỗi câu ghi `clause_review`; `reviewed` vẫn false — người duyệt chấm nhãn điều khoản, chưa
  duyệt cả câu). Phần B (30 câu trả lời để hiệu chỉnh judge) chưa ai chấm. `ci_gate` in bảng thắng/thua theo câu;
  câu nhiều điều khoản đo bằng `multi_coverage_at_k` (recall@1 của chúng luôn = 0 theo định nghĩa).
- **Agentic RAG — BẬT, `AGENT_RESEARCH_ROUNDS=1`** (`src/agent/research.py`, 2026-11-09): sau truy hồi + lọc hiệu
  lực, nếu các đoạn dẫn tới điều chưa có, MỘT lời gọi LLM (`agent-research`) trả JSON: `enough` / `fetch` (chọn
  mã R* trong danh sách ứng viên do đồ thị dẫn chiếu giải sẵn — kèm tiêu đề điều + câu dẫn gốc; LLM không tự viết
  số hiệu) / `search` (1 câu con → `retrieve_with_context` cùng ctx, ≤3 đoạn mới). Không có ứng viên ⇒ không gọi
  (giữ ngân sách 1 lời gọi của `test_llm_budget`); lỗi LLM/JSON ⇒ fail open. Đoạn thêm mang `graph_via`
  (fetch) / `agent_query` (search) ⇒ `_budget` xếp chỗ trước. Chạy ở cả REST (`research_node` giữa
  `do_temporal_filter` và `do_grade`, chỉ lượt đầu) và WS (bước UI "Tìm thêm" / "Đánh giá đủ thông tin").
  Đo: `temporal_eval.py --arms agentic`. Multi-hop: gold trong prompt 0.913 → 1.000, mh_01 (Điều 23 → Điều 67)
  được sửa, p50 truy hồi 0.6 → 3.3 s. **legal_qa_200 chưa đo xong: FPT key trả 401 từ 20:49 09/11** (LLM lẫn
  rerank) — chạy lại khi có key. Đã thấy: agent đi tìm thừa vì tưởng phần trích 500 ký tự là thiếu nội dung
  (lh_m02) → prompt đã nói rõ toàn văn có trong prompt trả lời; CHƯA đo lại sau sửa.
- **Knowledge graph dẫn chiếu — BẬT, `GRAPH_EXPAND=1`** (`src/rag/legal_graph.py`, bật lại 2026-11-09): nút là
  điều (doc_id, Điều), cạnh là "Điều N của <văn bản>" trích bằng quy tắc từ văn bản chunk (corpus hiện tại: 1017
  điều, 1125 cạnh, 537 khác văn bản). Dựng từ node BM25 + vector lúc khởi động VÀ sau upload/reload
  (`main.build_legal_graph`). Tên văn bản giải theo thời kỳ ("Luật Bảo hiểm xã hội" năm 2015 → 58/2014, năm 2025 →
  41/2024); văn bản ngoài corpus bỏ qua. Mỗi câu: top-8 → các điều chúng dẫn tới (chưa có mặt, đúng phiên bản hiệu
  lực/ACL) → xếp RRF(số phiếu × IDF in-degree, cosine câu hỏi) → nối `graph_expand` điều, mang `graph_via` lên
  trace. `generator._budget` xếp chỗ cho đoạn đồ thị TRƯỚC (đoạn truy hồi hạng thấp nhất nhường chỗ) và
  `_build_context` ghi "(Điều được dẫn chiếu từ đoạn [j])". Vì sao từng tắt (10-19): đoạn đồ thị nối cuối bị ngân
  sách prompt cắt trước tiên. Đo lại 2026-11-09 (đầu cuối FPT, arm pre_filter, k=0→1): legal_qa_200 0.962→0.990
  (+6/−0; thật 3 — lh_b02a/b, g2_b031; 3 còn lại là bộ chấm so chuỗi chê "0,5 tháng"), multi-hop 0.913→0.957 (+1
  cũng do bộ chấm); k=2 không hơn. Chưa giải: mh_01 — Điều 23 dẫn 5 điều, đúng là Điều 67 nhưng xếp hạng 3 (thử
  cross-encoder: hạng 4, không dùng). Audit cạnh (chấm tay 10-19): precision 49/50, recall 32/32 với đích trong
  corpus. Xem quan hệ: `python scripts/export_legal_graph.py --out <file>`.
- **GraphRAG + agentic nhiều tool (2026-11-10)** — `src/rag/graphrag.py`, dựng offline `python scripts/build_graphrag.py`
  → `data/graph/{article_lineage,communities}.json` (commit, Dockerfile chép vào image; runtime không phụ thuộc model
  embedding). (1) **Phả hệ phiên bản**: cặp văn bản thay thế lấy từ manifest (`thay_the`/`bi_thay_the_boi`), cặp điều =
  mutual best 0.5·cosine + 0.5·Jaccard tiêu đề ≥ 0.70 → 169 cạnh / 6 cặp văn bản; chấm tay 40 cặp ~37 đúng ⇒ chỉ là ỨNG
  VIÊN cho agent chọn. (2) **Cụm chủ đề**: Louvain (resolution 4.0) trên cạnh dẫn chiếu + phả hệ + điều liền kề cùng
  chương → 67 cụm (55 xuyên văn bản), nhãn/tóm tắt Gemini viết từ tiêu đề, kiểm số bịa; tóm tắt KHÔNG vào prompt trả lời.
  Agent (`src/agent/research.py`) thêm tool `versions` (chỉ khi `_CHANGE_RE`: lấy phiên bản trước/sau, bỏ qua lọc hiệu
  lực, giữ tenant/ACL; prompt ghi "KHÔNG áp dụng tại ngày tra cứu") và `overview` (global search; **TẮT**,
  `AGENT_OVERVIEW=false`: 5 câu tổng quát không thắng câu nào, gr_g01 độ phủ 0.75→0.50). Mỗi vòng tính lại ứng viên;
  `enough` kèm mã hành động vẫn thực hiện; `_budget` giữ chỗ cho điều đang được so (`lineage_of`); lỗi LLM của agent gắn
  cờ `agent_research_failed`. Gold `data/eval/graphrag_questions.json` (11 câu thay đổi + 5 tổng quát, Claude soạn từ
  nguyên văn, `reviewed: false`). Đo Gemini local (chỉ câu `n_degraded`-sạch; quota Gemini làm hỏng 4–13/16 câu mỗi lượt —
  dùng `--pace 30`): 16 câu: pre_filter 8, agentic cũ 6, agentic mới 12; 6 câu thay đổi sạch ở lượt cuối: mới 6/6 (gold
  trong prompt 1.0) vs pre_filter 2/6. p50 truy hồi agentic 3–8 s (Gemini). **Production (FPT) CHƯA đo**; legal_qa_200
  chưa đo lại (trigger regex chỉ khớp 0 câu CHANGE / 9 câu BROAD trong 231 câu gold cũ).
- LLM (production; local đã sang Gemini 2026-11-09, xem đầu mục): **chỉ FPT AI Marketplace** (2026-10-18): `GEMINI_GENERATION_MODELS`, `GEMINI_GENERATION_MODELS_COMPLEX`,
  `GEMINI_JUDGE_MODELS` để TRỐNG ở `.env` và Render ⇒ không còn cặp Gemini; FPT hỏng cả hai model thì trích
  nguyên văn nguồn (`used_llm=extractive_fallback`; từ 2026-11-13 thay bằng thông báo không có LLM, `llm_unavailable`). Bật lại Gemini = điền lại 3 biến (code giữ nguyên;
  test ép default qua `conftest.py`). Mô tả cơ chế khi còn Gemini (2026-10-17): `_gemini_pairs` đặt các
  cặp `("fpt", model)` từ `FPT_MODELS` lên đầu vòng xoay, nên mọi call site (`gemini_generate`,
  `stream_answer`, normalize-query trong graph) thử FPT trước; lỗi FPT nào
  (kể cả 401) cũng cooldown model đó rồi rơi về Gemini (`gemini-3.8-flash`, phân loại
  `gemini-3.5-flash-lite`, 3 key × `GEMINI_GENERATION_MODELS`); hết mọi cặp thì trích nguyên
  văn nguồn. FPT gọi bằng `requests` tới `https://token-api.fpt.ai/v1/chat/completions`
  (OpenAI-compatible; `mkp-api.fptcloud.com` trả 401 với key token-api), không cài
  `openai`/`litellm`. Luôn gửi `chat_template_kwargs.enable_thinking=false`: bật suy luận thì
  Qwen3.8-27B mất 23s cho câu 1 dòng (quá timeout 20s của router). `used_llm` = `fpt`/`gemini`
  theo nhà cung cấp thật sự trả lời. Lượt gọi Qwen đầu tiên sau lúc nhàn rỗi có thể treo tới
  timeout (đo 2026-10-17, phía FPT) → cooldown 120s, model kế tiếp gánh.
  Round-robin cursor chỉ xoay phần Gemini. Đã gỡ Groq, embedding local và HF Inference API.
  UI web đi WebSocket → `stream_answer`, eval đi `generate_answer`: từ 2026-10-18 hai đường cùng gắn
  `_as_of_block` (trước đó đường stream không có ngày tra cứu). Sửa prompt thì sửa `_SYSTEM_PROMPT` —
  dùng chung cho cả hai.
  **Phân tích trước, trả lời sau** (`_analysis_block`, 2026-10-18): câu Có/Không (`_YES_NO_RE`) HOẶC câu
  tình huống dài (`_is_complex_query`) — 76/208 câu gold — gọi thêm một lượt `analyze-conditions` (xác định
  đúng trường hợp → trích quy định kèm [N], trường hợp riêng ưu tiên hơn quy định chung → áp vào dữ kiện →
  kết luận; không có quy định cho đúng trường hợp thì ghi "không có", không suy từ trường hợp khác) rồi nối
  phân tích vào ngữ cảnh của lượt trả lời; cả `generate_answer` lẫn `stream_answer` (stream vẫn stream —
  phân tích xong mới bắt đầu). Lỗi thì bỏ qua. Lý do: rule 8 BLUF + suy luận tắt ⇒ Qwen chốt đáp án trước
  khi xét quy định nào áp dụng — `lh_m05b` (16 năm đóng, Luật 41/2024 chỉ cần 15) 10/24 → 12/12; `g3_cv06`
  (vợ sinh con thứ hai → điểm c 10 ngày, model chọn điểm a 05 ngày) 10/12 → 12/12; phân tích p50 ~1.9s.
  `g2_b031` sai vì truy hồi (Luật BHXH 2024 Điều 98 hạng 28, người duyệt gắn `truy_hoi_khac`) — giờ trả lời
  "chưa tìm thấy" thay vì suy "20 năm" từ quy định chuyển tiếp. Đã đo và loại: rule "trí nhớ có thể là luật cũ"
  5/12; BLUF "điều kiện trước" 5/12, 4/12; bỏ BLUF 11/12 nhưng 208 câu thêm 2 lỗi thật; DeepSeek trước Qwen
  thua 6 (`lh_o02` trả lời câu ngoài phạm vi); `enable_thinking` cho câu phức tạp p95 sinh 61s; kiểm SAU
  bản nháp (verifier) 10/12 — model tự phân tích đúng nhưng so với bản nháp lại ghi "GIỮ". So phương án đổi
  prompt/model thì đọc từng câu đổi kết quả — chấm chuỗi thiên vị cấu hình đang chạy (LESSONS).
  Rule 8 (BLUF) chỉ áp khi các đoạn CÓ nội dung được hỏi; không có thì không nêu con số, dùng khuôn hỏi lại
  của rule 4 (2026-10-18 — DeepSeek nêu "1,5%" BHYT theo trí nhớ cho câu ngoài phạm vi `lh_o02` 4/12 → 0/12).
  **Model dự phòng phải eval như model chính:** DeepSeek gánh câu đầu sau mỗi lần Qwen treo/cooldown.
  `generate_answer` trả `model`, report eval ghi `model` từng câu; DeepSeek trả lời cả 208 câu:
  `reports/eval_e2e_deepseek_first.json` (0.981, ngoài phạm vi 9/9). Đo DeepSeek: `FPT_MODELS=DeepSeek-V4-Flash,Qwen3.8-27B`.
  Chạy 2 eval đầu cuối song song trên cùng key FPT = 429 embedding — chạy tuần tự.
- Frontend: React + Vite (port 5174), proxies `/api` → backend port 8081

**Deploy (2026-07, theo default-tech-stack skill):**
- Local dev: như cũ, không đổi gì (`.\start.ps1`)
- Production: **chỉ Render, một service** (2026-10-02): `https://documindai-pd0r.onrender.com`
  (service `DocuMindAI`, `srv-daron9h7lnhs73e89nkg`) phục vụ cả UI (Dockerfile build React vào
  `dist/`) lẫn API, cùng domain — không cần `VITE_API_URL`/`ALLOWED_ORIGINS`
  cho UI của chính nó. Service này tạo tay, KHÔNG qua Blueprint: env trong `render.yaml` không
  tự áp, phải điền ở dashboard (thiếu `VECTOR_STORE_PROVIDER=qdrant` = Chroma rỗng trong
  container; thiếu `ENVIRONMENT=production` = trace mang nhãn `development`, `/docs` mở).
- Đã xoá CI/CD Railway (`.github/workflows/deploy.yml`, `railway.toml`, `deploy_railway.ps1`,
  `scripts/start_railway.sh`) — không còn dùng Railway ở bất kỳ đâu trong repo
- Không dùng Supabase/Postgres — dự án không có bảng quan hệ nào (chỉ log JSONL)

## 2026-12-16 (đêm, nhánh night/2026-12-10) — eval cấp agent offline
- Tách `graph.fast_route()` khỏi `router_node` (không đổi hành vi) để đo đúng code router. `eval/route_eval.py`: 236 câu có nhãn agent gán → accuracy 0,919 (0,933 trên 56,8% câu đường tắt quyết); yếu: `compliance_check` (7 nhầm dương), `false_premise` (recall 0,29 offline). Không đo router LLM, cổng phạm vi LLM (44 câu loại).
- `eval/judge_calibration.py` + CSV 50 câu chấm mù, `human_label` để trống cho chủ repo. Chưa có κ. `reports/eval_e2e.json` mang `git_sha ...-dirty`, nên câu trả lời trong CSV là của lần chạy chưa commit.
- Test mới: `tests/test_agent_eval.py`.
