# Tasks

## Đã xong (gần đây)
- [x] Cổng phạm vi do LLM quyết (`_normalize_query` → `{query, scope}`), regex chỉ còn lời chào nguyên câu; cổng cosine ở generator cho mọi đường; hết LLM thì báo "không có LLM", bỏ trích nguyên văn; bộ đo `data/eval/scope_questions.json` + `eval/scope_eval.py` (13/11)
- [x] GraphRAG mở rộng theo dẫn chiếu (`GRAPH_EXPAND=1`) + vòng research agent (09/11, theo AGENTS.md thư mục chung: chưa commit)
- [x] Local chuyển hẳn sang Gemini, đo lại legal_qa_200 và multi-hop (10/11)
- [x] Nhánh `feat/platform-upgrade` (worktree `DocuMindAI-platform/`): DOCX/XLSX, human approval, ACL eval, nDCG, `/api/v1/metrics` — đã push, chưa PR

## Tiếp theo (lần lượt từ trên xuống)
- [ ] Người duyệt `data/eval/scope_questions.json` (Claude soạn, `reviewed: false`)
- [x] Harness: REST và WS cùng một lõi điều phối (`src/agent/harness.py`), ngân sách mỗi lượt, giảm độ trễ (30/12, nhánh `feat/harness`)
- [ ] Độ trễ, nếu cần thấp hơn p50 2,5 s: bỏ hoặc gộp lời gọi research khi truy hồi đã đủ (phải đo lại độ đúng trên 208 câu)
- [x] Chuyển production sang Gemini (đang chạy, kiểm 28/12) và job eval CI sang Gemini (29/12)
- [x] Sửa vòng xoay model làm demo chậm / báo nhầm "không có LLM" (29/12)
- [x] `tests/test_event_loop.py` treo khi chạy riêng file (30/12: test vá sai chỗ và đợi "done" mãi khi server báo lỗi)
- [ ] Đo lại accuracy đủ 208 câu với cấu hình flash-lite 3.5 + 3.1
- [x] Production chuyển sang corpus mới `documind_legal_gemini001` (29/12)
- [ ] Hoàn tất và commit WIP hiện tại trên `fix/oos-fallback-model-verdict-gold` (52 file, của session khác)
- [x] Gom quy tắc từ `AGENTS.md` về `docs/RULES.md`; `CLAUDE.md` = `@AGENTS.md` (10/12; AGENTS.md 487→345 dòng, phần trạng thái dài chưa rút)
- [ ] Tách phần kém ~5 điểm của Gemini so với FPT: flash-lite hay thiếu reranker

## Duyệt 11/12 (user duyệt đề xuất của bộ chạy đêm, làm lần lượt)
- [x] Test parity REST vs WS (`tests/test_rest_ws_parity.py`, LLM giả, offline; 11/12): `sources`/câu trả lời khớp ở 2 ca; ca chunk hết hiệu lực từng xfail, đã pass từ 12/12 khi WS gọi `temporal_filter_node`
- [x] (11/12) Rút phần "Trạng thái hiện tại" của `AGENTS.md` sang `docs/PROGRESS.md`; AGENTS.md chỉ giữ link docs/, trạng thái 3–5 dòng, gotcha. Bỏ ghi chú "venv không khả dụng" nếu đã lỗi thời. Không mất thông tin
- [x] (11/12 đêm; còn thiếu: người duyệt nhãn + chạy đo) Script tải bộ câu hỏi pháp luật Việt Nam mở (HuggingFace) làm gold set độc lập; chỉ dùng dataset có licence rõ, ghi nguồn + licence vào docs, data để ngoài repo. Nhãn vẫn cần user duyệt trước khi dùng làm số chính thức
- [ ] Người duyệt `open_legal_qa.json` (32 ứng viên answer + 402 out_of_scope, xem `docs/corpus/open_legal_qa.md`), rồi chạy cổng phạm vi/accuracy trên đó khi có LLM + index

## Đêm 16/12 (eval cấp agent, offline)
- [x] `eval/route_eval.py` + `data/eval/route_labels.json` (nhãn agent, `reviewed: false`) + `reports/route_baseline.json`; cổng accuracy −0,02 trong `tests/test_agent_eval.py` (cơ chế `eval/ci_gate.py --route`)
- [x] `eval/judge_calibration.py` (κ + % đồng thuận) + `data/eval/judge_labels_todo.csv` (50 câu, `human_label` trống)
- [ ] Chủ repo điền cột `human_label` của `data/eval/judge_labels_todo.csv`, chạy `python eval/judge_calibration.py kappa data/eval/judge_labels_todo.csv`, ghi κ vào `EVALUATION.md` mục 7
- [ ] Người duyệt `data/eval/route_labels.json` (đặc biệt 4 `eligibility`, 3 `compliance_check`, ranh giới `compare`/`simple_qa`)
- [ ] Xem lại từ khoá `compliance_check` ("có được" + chữ số) bắt nhầm 7/195 câu `simple_qa` trong route eval; và cue `false_premise` chỉ bắt 2/7 câu gold (còn lại nhờ router LLM, chưa đo)
