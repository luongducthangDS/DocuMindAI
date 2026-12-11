# Progress

Chi tiết đầy đủ: `CLAUDE.md` / `AGENTS.md` mục "Trạng thái hiện tại", và `AGENTS.md` của thư mục chung `01-ai-engineering`.

## Trạng thái (2026-11-13)
- Cổng phạm vi: LLM quyết (`_normalize_query`), cosine là lớp dự phòng ở generator. Trên câu LLM trả lời được: 0 chặn nhầm, 0 lọt (55 câu bẫy + 208 gold). 45/263 lượt gọi Gemini lỗi 429/503 — khi đó chỉ còn prompt trả lời + cosine. Hết mọi LLM ⇒ báo "không có LLM", không trích nguyên văn nữa. Chưa commit, chưa đo đầu cuối (accuracy legal_qa_200) sau thay đổi.

## Trạng thái (2026-11-11)
- Nhánh đang mở: `fix/oos-fallback-model-verdict-gold` (đồng bộ origin) với 52 file thay đổi chưa commit (session khác).
- **Local dùng Gemini** từ 09/11 (FPT key 401): flash-lite, `gemini-embedding-001`, collection `documind_legal_gemini001` (1249 đoạn, fingerprint `5ce81d96ccb9`), reranker tắt.
- Đo 10/11 trên Gemini: legal_qa_200 pre_filter 0,933 (FPT 0,990), agentic 0,947; multi-hop pre_filter 0,826, agentic 0,913; p50 3,0 s / 4,3 s. 8/208 câu rơi về trích nguyên văn do 429/503.
- **Production** (Render + Qdrant `documind_legal_fpt`) vẫn trỏ FPT nên đang hỏng tới khi có key mới hoặc đổi env.
- PR #13: job test pass, job eval fail vì secret FPT 401.

## Bước tiếp theo
Mục đầu tiên chưa tick trong `TASKS.md` (cần key / quyết định của user).

## 2026-12-10 (đêm, nhánh night/2026-12-10)
- Gom quy tắc: mục Corpus & Compliance, Config .env, Lưu ý kỹ thuật chuyển nguyên văn sang `docs/RULES.md`; `CLAUDE.md` còn `@AGENTS.md` (bản cũ lệch, thiếu mục table_lookup/calculate). Không đổi code hành vi. Chưa rút phần "Trạng thái hiện tại" của AGENTS.md.

## 2026-12-11 (đêm, nhánh night/2026-12-10)
- Thêm `tests/test_rest_ws_parity.py` (offline, LLM + truy hồi giả; đồ thị và `stream_answer` chạy thật): REST và WS cho cùng câu trả lời + `sources` ở ca có trích dẫn và ca không trích dẫn.
- Phát hiện lệch thật: WS không qua `temporal_filter_node`, chunk hết hiệu lực do vector store trả về vẫn vào prompt/sources (REST lọc). Thực tế vector store đã lọc theo `RetrievalContext` nên chỉ là lớp thứ hai; ghi bằng test xfail strict, gỡ khi gộp WS vào LangGraph. WS cũng không chạy grade/reformulate (chưa có test).
- pytest toàn bộ: 858 passed, 3 skipped, 1 xfailed (venv dùng: `agentic/DocuMindAI/.venv`).
