# Tasks

## Việc mới 17/12 (làm trước, offline, không cần khoá API)
- [x] (17/12; held-out 0,896→0,974, xem EVALUATION.md mục 7) **D1 Nâng route accuracy ở hai nhóm yếu**: `compliance_check` precision 0.12 và `false_premise` recall 0.29 (số từ `reports/route_eval.json`).
  Chia `data/eval/route_labels.json` thành dev và held-out (seed cố định, lưu id vào `data/eval/route_split.json`); chỉ xem lỗi và chỉnh luật cue trên dev.
  Báo cả hai số dev và held-out. Không sửa nhãn để được điểm, không nới cổng. Chỉ nâng `reports/route_baseline.json` khi held-out cũng tăng.
  Nhãn vẫn là của agent (`reviewed: false`): ghi rõ điều đó và rủi ro khớp quá mức vào `EVALUATION.md` mục 7.
- [x] (17/12) **D2 Demo bắt regression**: `scripts/demo_regression.py` làm hỏng CÓ CHỦ Ý một luật cue trên bản sao/monkeypatch trong bộ nhớ (không sửa file nguồn thật),
  chạy `route_eval` + `ci_gate --route`, in bảng baseline vs bản hỏng và xác nhận cổng trả exit code ≠ 0. Test pytest khẳng định cổng fail với bản hỏng.
  `EVALUATION.md` thêm mục ngắn "Demo regression" (cách chạy, kết quả thật vừa chạy).

## Đã xong (gần đây)
- [x] Cổng phạm vi do LLM quyết (`_normalize_query` → `{query, scope}`), regex chỉ còn lời chào nguyên câu; cổng cosine ở generator cho mọi đường; hết LLM thì báo "không có LLM", bỏ trích nguyên văn; bộ đo `data/eval/scope_questions.json` + `eval/scope_eval.py` (13/11)
- [x] GraphRAG mở rộng theo dẫn chiếu (`GRAPH_EXPAND=1`) + vòng research agent (09/11, theo AGENTS.md thư mục chung: chưa commit)
- [x] Local chuyển hẳn sang Gemini, đo lại legal_qa_200 và multi-hop (10/11)
- [x] Nhánh `feat/platform-upgrade` (worktree `DocuMindAI-platform/`): DOCX/XLSX, human approval, ACL eval, nDCG, `/api/v1/metrics` — đã push, chưa PR

## Tiếp theo (lần lượt từ trên xuống)
- [ ] Người duyệt `data/eval/scope_questions.json` (Claude soạn, `reviewed: false`)
- [ ] Gộp đường WS vào LangGraph (`run_agent` streaming) để REST và UI chạy một pipeline (đã xong 12/12: WS dùng chung `temporal_filter_node`; 13/12: WS cũng chạy vòng grade→reformulate như REST; 14/12: WS chạy intent compliance_check như REST; 17/12: WS chạy compare/summarize/report qua node REST khi từ khoá bắt được; 17/12 đêm: WS dùng chung `fast_route` + `router_node` của REST, test bằng LLM giả; 17/12 đêm 2: intent `smalltalk` do router LLM trên WS giờ trả câu chào như REST, test bằng router giả; còn: kiểm chứng với LLM thật)
- [ ] Có FPT key mới (401 từ 09/11) hoặc chuyển production sang Gemini: production (Render + Qdrant `documind_legal_fpt`) đang hỏng
- [ ] Thay secret `FPT_API_KEY` trong GitHub Actions để job eval của PR #13 chạy lại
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
- [x] (17/12, đã xử lý bởi D1; chạy lại `route_eval.py`: compliance_check P/R 1,0 trên 3 câu, false_premise P/R 1,0 trên 7 câu; còn rủi ro khớp quá mức, xem EVALUATION.md mục 7) Xem lại từ khoá `compliance_check` ("có được" + chữ số) bắt nhầm 7/195 câu `simple_qa` trong route eval; và cue `false_premise` chỉ bắt 2/7 câu gold (còn lại nhờ router LLM, chưa đo)
