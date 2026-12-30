from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Phạm vi sản phẩm ──────────────────────────────────────────────────────────
# NGUỒN SỰ THẬT DUY NHẤT cho "DocuMind AI trả lời về cái gì". Mọi prompt, message
# từ chối và nhãn UI phải lấy từ đây — trước đây 5 nơi tự khai báo scope riêng và
# cả 5 đều nói "tài liệu ngân hàng" sau khi corpus đã pivot sang lao động/BHXH.
# Đổi phạm vi corpus ⇒ sửa 3 hằng số này + frontend/src/main.tsx (PRODUCT).
DOMAIN_NAME = "pháp luật lao động và bảo hiểm xã hội Việt Nam"
DOMAIN_SCOPE = (
    "Bộ luật Lao động, Luật Bảo hiểm xã hội, Luật Việc làm cùng các nghị định, "
    "thông tư hướng dẫn"
)
DOMAIN_TOPICS = (
    "hợp đồng lao động, tiền lương, thời giờ làm việc, kỷ luật lao động, "
    "bảo hiểm xã hội, bảo hiểm thất nghiệp, hưu trí"
)

# FPT AI (OpenAI-compatible) — LLM chính + reranker. Không phải mkp-api.fptcloud.com:
# key token-api trả 401 ở đó (đo 2026-10-17).
FPT_API_BASE = "https://token-api.fpt.ai/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM — FPT AI Marketplace là nhà cung cấp CHÍNH (2026-10-17), Gemini dự phòng.
    # Mọi lời gọi LLM vẫn đi qua src.rag.generator.gemini_generate / _gemini_pairs:
    # các model FPT đứng đầu vòng xoay, hỏng hết mới tới (key x model) Gemini.
    # FPT_API_KEY rỗng = bỏ qua FPT, chạy chỉ Gemini như trước.
    fpt_api_key: str = ""
    fpt_models: str = "Qwen3.8-27B,DeepSeek-V4-Flash"
    google_api_key: str = ""
    google_api_key_2: str = ""
    google_api_key_3: str = ""
    gemini_judge_models: str = "gemini-3.5-flash-lite"
    # gemini_generation_models: danh sach model Gemini cho generation, phan cach dau phay.
    # Theo gemini.md: Default Model la gemini-3.8-flash; High-speed / Lightweight la gemini-3.5-flash-lite.
    # Tuyet doi khong dung gemini-2.5-flash, gemini-2.5-pro, gemini-2.5-flash-lite (da deprecated HTTP 404).
    gemini_generation_models: str = "gemini-3.8-flash,gemini-3.5-flash-lite"
    # Tier "khó": dùng khi generator._is_complex_query() đánh giá câu hỏi phức tạp
    # (dài, so sánh nhiều văn bản, hội thoại nhiều lượt).
    gemini_generation_models_complex: str = "gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash"

    # Langfuse — LLM observability tùy chọn (trace/span cho toàn bộ agent run:
    # router, retrieve, grade, reformulate, answer — xem src/langfuse_otel.py).
    # Rỗng => tắt, không lỗi gì. Gửi bằng OTLP/HTTP thuần qua `requests` (đã có
    # sẵn), KHÔNG dùng SDK chính thức: langfuse-python (OTel-based, >=4.x) đòi
    # opentelemetry-api/sdk>=1.33.1; nâng 2 gói đó trong venv này để lại
    # opentelemetry-exporter-otlp-proto-grpc==1.27.0 (dependency của chromadb)
    # lệch version — đã thử cài thật, ImportError phá 17 test không liên quan
    # gì tới LLM. 2026-09-22: dry-run pip không báo lỗi trên giấy nhưng bản grpc
    # exporter vẫn cũ hơn nhiều so với bản SDK kéo lên — quyết định giữ nguyên
    # REST thuần, đã đổi sang endpoint OTel (/api/public/otel/v1/traces) vì
    # Legacy Ingestion API (/api/public/ingestion) sunset trên Langfuse Cloud
    # 16/11/2026. Lấy keys tại cloud.langfuse.com (free tier) hoặc set
    # langfuse_host nếu tự host / dùng vùng US, JP, HIPAA.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    # .env dùng tên LANGFUSE_BASE_URL (theo langfuse-cli) — field vẫn tên
    # langfuse_host trong code, nên khai báo alias tường minh; nếu chỉ dựa vào
    # case_sensitive=False mặc định, pydantic-settings chỉ khớp LANGFUSE_HOST,
    # LANGFUSE_BASE_URL trong .env bị bỏ qua lặng lẽ.
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
    )
    # Embedding chạy qua Gemini Embedding API — gemini.md quy định luôn dùng gemini-embedding-2.
    # Collection mang nhãn model đã index; lệch nhãn ⇒ EmbeddingModelMismatch lúc mở
    # store, nên đổi giá trị này BẮT BUỘC chạy: python scripts/reembed_corpus.py --yes
    embedding_model: str = "gemini-embedding-2"

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_endpoint: str = "https://api.smith.langchain.com"
    langchain_api_key: str = ""
    langchain_project: str = "documind-ai"

    # HuggingFace
    hf_token: str = ""

    # Vector store — "chroma" (mặc định, local/self-hosted) hoặc "qdrant" (Qdrant Cloud,
    # xem default-tech-stack: production nên dùng Qdrant Cloud). Đổi provider chỉ cần
    # đổi biến này + set QDRANT_URL/QDRANT_API_KEY, không cần sửa code retrieval.
    vector_store_provider: str = "chroma"

    # ChromaDB
    chroma_host: str = ""
    chroma_port: int = 8000
    chroma_collection: str = "documind_legal"

    # Chroma Cloud — chỉ dùng cho scripts/copy_chroma_to_cloud.py (bản sao để xem
    # dữ liệu trên dashboard), retrieval production không đọc từ đây.
    chroma_cloud_api_key: str = ""
    chroma_cloud_tenant: str = ""
    chroma_cloud_database: str = ""

    # Qdrant Cloud
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "documind_legal"

    # FastAPI
    api_host: str = "0.0.0.0"
    api_port: int = 8081
    environment: str = "development"
    allowed_origins: str = "http://localhost:8501"

    # Khoá quản trị cho /upload và /reload (header X-Admin-Key). Rỗng = hai route
    # đó luôn 401 — đóng hẳn chứ không mở hẳn. Render tự sinh (render.yaml).
    api_secret_key: str = ""

    # Rate limiting
    rate_limit_per_minute: int = 10

    # Runtime resource controls
    # initialize_rag_on_startup=True: pre-warms embedder + ChromaDB during lifespan startup,
    # avoiding cold-start on first user query (~8-12s penalty). Set False for dev/local.
    initialize_rag_on_startup: bool = True
    # enable_reranker=True: có FPT_API_KEY thì rerank qua FPT /v1/rerank (không nạp model,
    # ~0.8s/câu); không có key thì cross-encoder local (~2.2GB RAM, cần requirements-rerank.txt).
    enable_reranker: bool = True
    # reranker_model: cross-encoder for reranking. Default is the multilingual
    # BGE reranker (handles Vietnamese natively). For low-RAM hosts you can fall
    # back to the smaller English "cross-encoder/ms-marco-MiniLM-L-6-v2" via .env,
    # but it scores Vietnamese pairs poorly. bge-reranker-v2-m3 ≈ 2.2GB on first download.
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # graph_expand: số đoạn nối thêm sau top-8 từ đồ thị dẫn chiếu (src/rag/legal_graph.py) — điều
    # mà các đoạn đã truy hồi dẫn tới. 0 = tắt. 2026-10-19 bị tắt vì đoạn đồ thị nối cuối bị ngân sách
    # prompt cắt trước tiên; nay generator._budget xếp chỗ cho nó trước. Đo lại 2026-11-09 (đầu cuối, FPT,
    # đường pre_filter = production, k=0 → 1): legal_qa_200 0.962 → 0.990 (+6/−0; 3 thật nhờ gold vào
    # prompt — lh_b02a/b, g2_b031 — 3 là bộ chấm so chuỗi), multi-hop 23 câu 0.913 → 0.957 (+1 cũng là
    # bộ chấm); k=2 không hơn k=1. Chưa giải: mh_01 (Điều 23 dẫn 5 điều, đúng là Điều 67, xếp hạng 3).
    graph_expand: int = 1
    # agent_research_rounds: số vòng agentic RAG (src/agent/research.py) — mỗi vòng 1 lời gọi LLM quyết định
    # đủ / lấy điều được dẫn chiếu / tìm thêm. 0 = tắt (RAG một lượt như trước). Chỉ gọi LLM khi các đoạn dẫn
    # tới điều chưa có. Đo 2026-11-09 (arm agentic vs pre_filter k=1): multi-hop gold trong prompt 0.913 → 1.000,
    # đúng đầu cuối +1 thật (mh_01) / −0 thật (mh_17 là bộ chấm); truy hồi p50 0.6 → 3.3 s. legal_qa_200 CHƯA đo
    # được: FPT key 401 từ câu 40; 37 câu hợp lệ 36/37 (lh_m02: gold vẫn trong prompt, LLM bỏ vế "02 tháng").
    agent_research_rounds: int = 1
    # Ngân sách một lượt hỏi (src/agent/harness.py): bước phụ bị bỏ khi còn <8 s hoặc sắp chạm trần
    # lời gọi; timeout từng lời gọi co theo thời gian còn lại.
    turn_deadline_s: float = 30.0
    turn_max_llm_calls: int = 6
    # agent_overview: tool global search theo cụm chủ đề (src/rag/graphrag.py) cho câu hỏi tổng quát. TẮT: đo
    # 2026-11-10 trên 5 câu tổng quát (data/eval/graphrag_questions.json, Gemini) không thắng câu nào, gr_g01 độ phủ
    # gold 0.75 → 0.50 (điều trong cụm đẩy điều truy hồi đúng ra khỏi prompt) — mà tốn thêm 1 lời gọi LLM.
    agent_overview: bool = False

    # QA tracker integrations (src/qa/integrations.py) — rỗng = dry-run, chỉ trả payload, không gửi.
    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: str = ""
    jira_project_key: str = ""
    gitlab_base_url: str = "https://gitlab.com"
    gitlab_token: str = ""
    github_token: str = ""
    testrail_base_url: str = ""
    testrail_user: str = ""
    testrail_api_key: str = ""

    # Storage
    data_dir: Path = Path("./data")
    reports_dir: Path = Path("./reports")
    logs_dir: Path = Path("./logs")
    sqlite_db: Path = Path("./data/documind.db")

    # Ingestion
    max_upload_size_mb: int = 10
    chunk_size: int = 512
    chunk_overlap: int = 64

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.reports_dir, self.logs_dir, self.data_dir / "raw",
                  self.data_dir / "processed", self.data_dir / "eval"):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
