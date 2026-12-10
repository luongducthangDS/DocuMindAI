# Rules

Nơi duy nhất cho quy tắc (gom từ AGENTS.md 2026-12-10). `AGENTS.md` là điểm vào + trạng thái; `CLAUDE.md` chỉ là `@AGENTS.md`. Bài học: `docs/LESSONS.md`.

## Bất biến
- Phạm vi sản phẩm chỉ khai báo ở `src/config.py` và `PRODUCT` trong `main.tsx`; prompt, message từ chối, nhãn UI phải lấy từ đó.
- Mọi tiêu chí trong `data/compliance/criteria.json` phải trích văn bản CÓ trong `data/raw/lao_dong/` (có test chặn).
- Phát hiện quyết định kỹ thuật sai hoặc xử lý sai (kể cả đoán thay vì đo, báo "đã verify" khi chưa) → thêm mục vào `docs/LESSONS.md` trong cùng commit với bản sửa.
- Danh tính index là hash nội dung; không suy khớp code/index từ git log hay số chunk.
- Chạy gì trên Qdrant từ máy local phải truyền `QDRANT_COLLECTION=documind_legal_fpt`, không thì rơi về collection cũ 3072-dim.
- Đổi embedding/model thì ghi rõ cấu hình cạnh mọi con số eval; không so số giữa hai cấu hình như cùng một hệ thống.

## AI không bao giờ được
- Commit `.env`, khoá API, `data/hf_cache/`.
- Đổi env production (Render, Qdrant) khi user chưa yêu cầu.
- Push hoặc merge khi user chưa yêu cầu.

## Chi tiết kỹ thuật (nguyên văn từ AGENTS.md)

### Corpus & Compliance

Corpus tại `data/raw/lao_dong/` — 20 văn bản, frontmatter YAML (`doc_id`, `so_hieu`, `ten`,
`ngay_hieu_luc`, `trang_thai`), thân bài chuẩn hoá theo `Điều ...`; `_versions/` chứa bản
sửa đổi ở cấp khoản. Bốn nhóm:
1. **Lao động**: `45-2019-QH14` (Bộ luật Lao động), `18-VBHN-VPQH`, `145-2020-ND-CP`, `10-2020-TT-BLDTBXH`.
2. **Lương tối thiểu**: `293-2025-ND-CP` (hiệu lực 01/01/2026, vùng I 5.310.000đ) thay `74-2024-ND-CP` (4.960.000đ).
3. **BHXH**: `41-2024-QH15` thay `58-2014-QH13`; nghị định/thông tư `115-2015`, `134-2015`, `158-2025`, `159-2025`, `59-2015-TT-BLDTBXH`, `11`/`12-2025-TT-BNV`.
4. **Việc làm & BHTN**: `74-2025-QH15` thay `38-2013-QH13`; `374-2025-ND-CP`, `28-2015-ND-CP`. Thêm `135-2020-ND-CP` (tuổi nghỉ hưu).

Cả bản cũ lẫn bản mới đều nằm trong index — đó là điều làm `as_of_date` có ý nghĩa.

Lệnh ingest tài liệu:
```powershell
# Ingest corpus lao động vào ChromaDB.
# BẮT BUỘC có --manifest: thiếu cờ này script rơi về chế độ quét thư mục, nuốt luôn
# _versions/ thành tài liệu độc lập (chunk rác thay vì 1249).
python scripts/ingest_documents.py --source-dir data/raw/lao_dong `
  --manifest docs/corpus/corpus_manifest.yaml --reset

# Xem trước số chunk mà không ghi vào DB
python scripts/ingest_documents.py --source-dir data/raw/lao_dong `
  --manifest docs/corpus/corpus_manifest.yaml --dry-run
```

**Access control / multi-tenant / point-in-time (DEC-0003):** mọi truy hồi đi qua
`RetrievalContext` (`src/rag/context.py`) — tenant + nhãn ACL + `as_of_date` compile thành
filter đẩy **xuống** vector store trước khi search. Bốn field metadata bắt buộc:
`tenant_id`, `acl_label`, `effective_from_i`, `effective_to_i` (ngày dạng int YYYYMMDD —
Chroma 0.6.3 không so sánh `$lte` trên chuỗi). Chunk thiếu 4 field này **biến mất khỏi mọi
kết quả**, nên sau khi ingest lại corpus cũ phải chạy:

```powershell
python scripts/backfill_access_meta.py          # xem trước
python scripts/backfill_access_meta.py --yes    # ghi
```

Tenant demo khai ở `data/tenants/tenants.json`; client gửi `x-api-key`, **không bao giờ**
tự khai `acl_labels` (server tra ra). Không header = ẩn danh, chỉ thấy `tenant_id=public`.
UI web **không** có ô nhập key (đã gỡ 2026-09-23) — luôn chạy ẩn danh/`public`; tenant
chỉ dùng qua API. WebSocket: trình duyệt không gắn được header lên handshake, nên client
gửi key trong message (`{"query": ..., "api_key": ...}`), server resolve theo từng lượt. Header vẫn
dùng được cho client không phải trình duyệt. `GET /api/v1/whoami` cho biết key ứng với
tenant nào. CORS phải giữ `X-API-Key` trong `allow_headers` (`src/api/main.py`).
`src/rag/temporal.py` vẫn chạy làm lớp lọc thứ hai — đừng gỡ.

`data/compliance/criteria.json` định nghĩa 6 tiêu chí kiểm định tuân thủ định lượng
(pass/fail) cho agent node `compliance_check`. Engine này phát ✅/❌ kèm trích dẫn nên là
đường đi thẳng tới "câu trả lời sai có thẩm quyền" — khi thêm tiêu chí:
- Số liệu phải tra từ chính văn bản trong `data/raw/lao_dong/`, không lấy từ trí nhớ.
- `so_hieu` phải trỏ tới văn bản CÓ trong corpus (test `TestCriteriaDataIntegrity` chặn).
- `anchors` (bắt buộc): cụm CHỦ ĐỀ — câu không chứa cụm nào thì tiêu chí được 0 điểm.
  `keywords` chấm theo tổng ĐỘ DÀI cụm khớp, ngưỡng `_MIN_KEYWORD_SCORE = 6`, chỉ để phân xử
  giữa tiêu chí cùng họ. Khớp theo ranh giới từ ("vùng i" ≠ "vùng iii"). Tránh cụm quá rộng.
- Chỉ khớp bằng từ khoá, trích số chỉ bằng regex, số phải nằm trong 30 ký tự quanh một anchor
  và mang đúng đơn vị/kỳ hạn của tiêu chí; không chắc thì `no_match`/`insufficient_info` → RAG.
  Đã gỡ (2026-10-18) đường khớp embedding (0/5 đúng) và LLM trích số (đoán "10 tháng lương" thành
  10 triệu): bản cũ phát ✅/❌ cho 42/83 câu gold có chữ số, 10 phán quyết sai tới tay người dùng.
  `test_gold_set_gets_verdicts_only_on_compliance_questions` chạy engine trên cả gold set (tất định).
  Eval đầu cuối (`temporal_eval.py`) gọi thẳng `generate_answer`, KHÔNG qua router/node này.
Đánh giá retrieval benchmark:
```powershell
python eval/run_evals.py --strategies dense rerank --retrieval-only --limit 5
```

### Config quan trọng (.env)

- `FPT_API_KEY`, `FPT_MODELS` — LLM chính (FPT AI Marketplace); key rỗng = chỉ Gemini.
  Test xoá `FPT_API_KEY` (`conftest.py::patch_settings`) để không gọi API thật.
- `GOOGLE_API_KEY`, `GOOGLE_API_KEY_2`, `GOOGLE_API_KEY_3` — 3 Gemini keys
- `GEMINI_JUDGE_MODELS` — danh sách model cho RAGAS eval & classification (mặc định `gemini-3.5-flash-lite`)
- `GEMINI_GENERATION_MODELS` — danh sách model Gemini cho generation (mặc định `gemini-3.8-flash,gemini-3.5-flash-lite`)
- `EMBEDDING_MODEL=Vietnamese_Embedding` (local; tên không bắt đầu bằng `gemini` = đi FPT) — nguồn sự thật duy nhất cho model
  embedding. Đổi giá trị này **bắt buộc** chạy `python scripts/reembed_corpus.py --yes`;
  collection mang nhãn model đã index, lệch nhãn là `EmbeddingModelMismatch` lúc mở store.
- `API_PORT=8081`
- **Không được** thêm `HF_HOME` vào `.env` — pydantic `extra_forbidden` sẽ reject
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` (hoặc `LANGFUSE_HOST`,
  cả hai tên đều được đọc) — tracing tuỳ chọn, rỗng thì tắt hẳn. Xem `src/langfuse_otel.py`:
  gửi OTLP/HTTP thuần qua `requests`, KHÔNG cài SDK `langfuse` chính thức (xung đột version
  `opentelemetry-api/sdk` với `chromadb` trong venv này — đã thử thật, phá 17 test). Một trace
  = một lượt `run_agent()`/1 câu hỏi WS, span con cho retrieve (`retriever`), mọi lời gọi Gemini
  (`generation`, kèm model/token/cost), compliance-check (`tool`).
  Trace ghi *quyết định kèm lý do* (`tests/test_trace_decisions.py`): mọi span có `environment` +
  `release` (git SHA, `-dirty` = code chưa commit), trace có metadata `index`
  (provider/collection/model/số chunk); tag `route:<vì sao ra intent>`, `as_of:`/`as_of_src:`,
  `abstained`/`uncited`/`invalid_citation`; span `retrieve-documents` (từng chunk: văn bản, điều,
  khoản, hiệu lực, điểm RRF/rerank + `cosine` dense + `bm25` thô — không kèm nội dung),
  `temporal-filter` (đoạn bị loại + lý do),
  `compliance-check` (tiêu chí, cụm từ khoá khớp + điểm, số trích được), `post-process`
  (`[n]` → điều nào). Lượt thử Gemini lỗi mà vòng xoay còn đi tiếp = WARNING, hết vòng = ERROR.
  Dựng payload trace không bao giờ được làm hỏng câu trả lời (`langfuse_otel.non_fatal`).
  Gửi: thread daemon, gửi lại 429/5xx/lỗi mạng, 4xx thì bỏ — mọi batch bị bỏ đều log WARNING
  (key sai = `HTTP 401`); lúc thoát `atexit` chờ tổng tối đa 5s rồi log số batch còn dở.
  Đọc trace bằng code: CHỈ `GET /api/public/v2/observations?fromStartTime=&toStartTime=`
  (`fields=core,basic,io,metadata,trace_context`) — org tạo sau 16/09/2026 bị chặn
  `/api/public/traces` (410 `LEGACY_API_UNAVAILABLE_FOR_NEW_ORGANIZATION`).
- `LANGCHAIN_API_KEY` / `LANGCHAIN_TRACING_V2` / `LANGCHAIN_PROJECT` — LangSmith, chạy song song
  Langfuse (bật cả hai = mỗi câu hỏi trace 2 nơi). Kiểm tra e2e (gọi Gemini + LangSmith thật):
  `python scripts/smoke_langsmith_e2e.py --n 15` (câu lấy từ gold set, mỗi chủ đề một câu).
  Trên LangSmith mọi lời gọi LLM là run `gemini-generate` (`@traceable` trên `gemini_generate`),
  mục đích thấy qua node cha. Langfuse xếp generation phẳng nên đặt tên theo mục đích:
  `route-intent`, `normalize-query` (câu độc lập + dấu + nhãn phạm vi), `grade-chunks`, `reformulate-query`,
  `generate-answer`(`-stream`), `summarize-document`,
  `compare-documents`, `eval-judge-faithfulness` — lời gọi mới phải truyền `name=`
  (`test_every_llm_call_site_names_its_purpose` chặn).

### Các lưu ý kỹ thuật

**HuggingFace cache:** Model nằm ở `data/hf_cache/`. Hệ thống có `G:\My Drive\HF_Cache_Models` (Google Drive, thường offline) được set làm `HF_HOME` trong system env. Mọi script cần force-set tất cả HF env vars sang local trước khi import `sentence_transformers`:
```python
for k in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "SENTENCE_TRANSFORMERS_HOME"):
    os.environ[k] = str(local_hf_path)
```

**Chunk (2026-10-18):** một Điều = một đoạn; điều > 4.000 ký tự tách theo khoản, điều có khoản sửa tại chỗ tách
quanh khoản đó (bỏ qua "2.", "3." nằm trong phần trích “…”). Mọi đoạn mang "Chương — Mục"; mảnh không mở đầu bằng
"Điều N." mang thêm "Điều N. Tiêu đề" + câu dẫn ≤ 300 ký tự (`chunker._article_head`). KHÔNG gắn tên văn bản lên mọi
đoạn — đo: recall@1 tăng nhưng độ phủ câu nhiều điều 0.941 → 0.853 (`reports/chunk_context_budget.json`). Chunker
làm rơi ≤ 6 từ của văn bản đã làm sạch (`TestChunksAreComplete`); kiểm lại toàn corpus bằng phép phủ cụm 8 từ.

**Ngữ cảnh LLM:** mọi câu nhận đủ top_n (8) đoạn, nguyên vẹn, trong ngân sách `_MAX_TOTAL_CHARS = 24_000`; đoạn không
vừa thì bỏ nguyên đoạn. Trước 2026-10-18 câu < 150 ký tự bị cắt còn 5 đoạn và mỗi đoạn cắt ở 3.000 ký tự — 3 câu gold
mất đoạn gold; bỏ cắt + header: accuracy 0.950 → 0.975, p50 đầu cuối 1.5 → 2.1 s.

**Score filtering:** `generator.py` lọc chunk có `score < 0.05` trước khi gọi LLM. Nếu tất cả chunk dưới ngưỡng → trả về message "không tìm thấy" + gợi ý upload, không gọi LLM, không show nguồn.

**LLM temperature:** `0.0` (không phải 0.1) để citation ổn định giữa các lần chạy.

**ChromaDB:** Dùng local `PersistentClient` (không cần server). HTTP server ở `localhost:8000` thường không chạy — `get_chroma_collection()` probe TCP 0.5s rồi đi thẳng xuống local, thay vì chờ `heartbeat()` hết 4.2s. Collection `documind_legal` đang có 1247 chunks (3072-dim, `gemini-embedding-2`), kèm metadata `embedding_model`/`embedding_dim` để phát hiện lệch model.

**Pin chromadb là 0.6.3 — chạy đúng `.venv` của repo:** Python global của máy có chromadb 1.5.9; chỉ cần mở `data/chroma_db/` một lần bằng bản đó là store bị migrate tại chỗ (thêm cột `schema_str`, `config_json_str` về `{}`, `index_metadata.pickle` của HNSW thành dict) và 0.6.3 hết mở nổi — mọi truy vấn trả 0 chunk. Khôi phục: `python scripts/repair_chroma_config.py` để vá config, `python scripts/restore_chroma_from_qdrant.py --yes` để dựng lại chunk+vector từ Qdrant (không re-embed, ~15 phút vì Qdrant free tier ở xa — cluster `australia-southeast1` GCP, theo URL trong log 2026-10-18).

**Đổi model embedding:** sửa `EMBEDDING_MODEL` trong `.env` → `python scripts/reembed_corpus.py --yes` (re-embed tại chỗ, giữ nguyên chunk + metadata temporal, tự sao lưu collection cũ sang `documind_legal__backup_<model cũ>`) → `pytest -q` + `python eval/temporal_eval.py`. So sánh ứng viên trước khi đổi: `python eval/embedding_ab.py --models current <model-moi>`.

**Cache HuggingFace:** mọi entrypoint gọi `use_local_hf_cache()` từ `src/hf_env.py` — không tự set biến env HF nữa (trước đây 8 bản sao, 4 biến thể, đã gây lỗi thật). Riêng embedder truyền `cache_folder` thẳng làm tham số vì `huggingface_hub` đóng băng đường dẫn cache ngay lúc import, mọi thao tác env sau đó là quá muộn.

**Vite proxy:** `frontend/vite.config.ts` proxy `/api` → `http://localhost:8081`. Nếu đổi port backend phải cập nhật cả đây. Production một service Render cùng domain nên không cần `VITE_API_URL` — chỉ set khi tách frontend ra domain khác (`frontend/.env.example`).

**Vector store provider:** mặc định `chroma`. Đổi sang Qdrant Cloud: chạy
`python scripts/migrate_chroma_to_qdrant.py --verify`, rồi set `VECTOR_STORE_PROVIDER=qdrant`
+ `QDRANT_URL` + `QDRANT_API_KEY` trong `.env`. Toàn bộ code retrieval (main.py init, BM25
corpus load, health check, direct-query fallback) đi qua `src/rag/vector_backend.py` nên
không cần sửa gì thêm — nhưng cần chạy migrate lại mỗi khi corpus đổi (script
đọc embeddings có sẵn trong Chroma, không re-embed).
