# DocuMind AI — AGENTS.md

**Trạng thái (tóm tắt, chi tiết + số đo ở [`docs/PROGRESS.md`](docs/PROGRESS.md) mục "Trạng thái chi tiết"):**
- Stack: FastAPI + LangGraph + Chroma/Qdrant (hybrid BM25+dense+RRF, reranker tắt) + React/Vite; production chỉ Render một service.
- Local, CI và production đều dùng Gemini (FPT key 401 từ 09/11). CI: Qdrant `documind_legal_gemini001` (1249 đoạn). **Production còn đọc `documind_legal` (1151 đoạn, corpus cũ)**; `render.yaml` vẫn ghi cấu hình FPT, env thật đặt ở dashboard.
- Bật: cổng phạm vi LLM, knowledge graph dẫn chiếu, agentic research, GraphRAG, intent `table_lookup`/`calculate`. Gold chính `data/eval/legal_qa_200.json` (208 câu, `reviewed: false`).
- Tích hợp QA agent ngoài (`../qa-agent-mcp`, CLI `documind` → MCP): xem `docs/qa-agents.md`.
- Gotcha: danh tính index = hash nội dung (không phải số chunk); chạy Qdrant từ local phải truyền `QDRANT_COLLECTION`; pin chromadb 0.6.3 (xem `docs/RULES.md`); số eval luôn kèm cấu hình. Test: `pytest -q --no-cov` bằng venv của repo hoặc `agentic/DocuMindAI/.venv`.
- Việc còn mở: `docs/TASKS.md`.


Project hướng dẫn cho Codex. Đọc file này trước khi làm bất cứ gì.

**Sai lầm & bài học:** khi phát hiện một **quyết định kỹ thuật sai** (chọn công nghệ, kiến
trúc, ngưỡng, dữ liệu) hoặc một **lần xử lý sai** (kể cả của Codex: đoán thay vì đo, báo
"đã verify" khi chưa) — thêm một mục vào `docs/LESSONS.md` **trong cùng commit** với bản
sửa. Không ghi bug lặt vặt. Định dạng và luật ghi ở đầu file đó.

## Project overview

AI agent RAG tra cứu **pháp luật lao động và bảo hiểm xã hội Việt Nam** — Bộ luật Lao động,
Luật BHXH, Luật Việc làm cùng nghị định/thông tư hướng dẫn. Trả lời kèm trích dẫn điều khoản,
từ chối khi câu hỏi ngoài phạm vi tài liệu đã nạp, và tra cứu được **theo thời điểm**
(`as_of_date`) vì nhiều văn bản trong corpus đã bị thay thế.

> **Phạm vi sản phẩm là nguồn sự thật, không phải văn bản tự do.** Khai báo ở
> `src/config.py` (`DOMAIN_NAME` / `DOMAIN_SCOPE` / `DOMAIN_TOPICS`) và
> `frontend/src/main.tsx` (`PRODUCT`). Mọi prompt, message từ chối, nhãn UI phải lấy từ đó —
> đừng viết lại chuỗi mô tả phạm vi ở chỗ khác.

## Quy tắc chi tiết (corpus, ACL, compliance, config .env, lưu ý kỹ thuật)

Đã chuyển nguyên văn sang [`docs/RULES.md`](docs/RULES.md) (mục "Chi tiết kỹ thuật") — đọc trước khi sửa ingest, ACL, `criteria.json`, `.env`, chunker, vector store.

## Chạy local

**Một lệnh duy nhất (mở 2 cửa sổ):**
```powershell
.\start.ps1
```
Mở 2 terminal riêng — backend + frontend. Chờ backend in `Application startup complete` (~25s) rồi mở UI.

**Thủ công (2 terminal):**
```powershell
# Terminal 1 — Backend (chạy trước)
uvicorn src.api.main:app --host 0.0.0.0 --port 8081 --reload

# Terminal 2 — Frontend (chờ backend sẵn sàng rồi mới chạy)
cd frontend
npm run dev
```

Mở `http://localhost:5174`. API docs: `http://localhost:8081/docs`.

## Cấu trúc thư mục quan trọng

```
src/
  api/          FastAPI app, routes (query, documents, health, reports)
  rag/
    embedder.py       SentenceTransformer embedder + Chroma/Qdrant client factories
    vector_backend.py Provider-agnostic vector store access (count/fetch/query) —
                       đổi VECTOR_STORE_PROVIDER không cần sửa call site nào khác
    retriever.py      Hybrid retriever + reranker, RetrievedChunk dataclass
    generator.py      LLM generation (chỉ Gemini, xoay key×model), score filtering
    compliance.py     Compliance-check engine (pass/fail theo tiêu chí JSON hand-curated)
  agent/
    graph.py      LangGraph agent graph
    memory.py     ShortTermMemory (cache in-process, max 10 turns, persist SQLite
                  qua session_id — sống qua được restart/redeploy)
  config.py       Pydantic settings — đọc từ .env
  logger.py       Loguru setup

frontend/src/
  main.tsx        React SPA — chat, docs list, PDF upload tabs
  styles.css

scripts/
  ingest_documents.py        Ingest thư mục .md bất kỳ (chunk theo Điều/Khoản) vào ChromaDB
  rebuild_chroma_direct.py   Ingest từ data/raw/ (dùng cho JSON pháp luật)
  expand_corpus.py           Crawl thêm văn bản
  migrate_chroma_to_qdrant.py   Migrate corpus ChromaDB local → Qdrant Cloud
                                 (đọc embeddings có sẵn, không re-embed)

eval/
  rag_comparison.py  Benchmark pipeline (RAGAS + local metrics)
  run_evals.py       Entry point eval
  metrics.py         Local metrics: hit_rate, MRR, citation_rate, ooc_refusal_rate
  corpus_llm_audit.py  Model FPT đọc từng đoạn corpus: loại đoạn + lỗi trích xuất (bảng vỡ, câu đứt,
                       lẫn nội dung). Cache theo hash đoạn; mặc định 80 RPM (FPT 100 RPM/model, chung
                       key với production). Kiểm toàn văn với nguồn: `python scripts/acquire_corpus.py`

logs/
  chat_history.jsonl   Log mỗi query/response (append, structured JSON; tự tạo lại khi chạy)
```

## Eval (RAGAS)

Chỉ chạy khi cần benchmark, không phải production. Gold set đang dùng:
`data/eval/temporal_questions.json` (30 câu lao động, có `source_clause`). Bộ 25 câu ngân
hàng tiền-pivot nằm ở `data/eval/_archive/` — không đo được gì trên corpus này:
```powershell
python eval/run_evals.py --strategies dense hybrid --output reports/ragas_50q.json
```

RAGAS dùng Gemini làm judge — 3 keys × 5 models = 15 pairs, rate limit 3 req/61s/pair.
Checkpoint tự động lưu tại `reports/ragas_checkpoints/` sau mỗi 10 câu.

## Nhật ký agent
- 2026-12-16: eval cấp agent offline — `eval/route_eval.py` (cổng accuracy trong pytest), `eval/judge_calibration.py` (κ; chờ người điền `data/eval/judge_labels_todo.csv`). Nhãn `route_labels.json` do agent gán, chưa duyệt. Chi tiết: `docs/PROGRESS.md`, `EVALUATION.md` mục 7.
