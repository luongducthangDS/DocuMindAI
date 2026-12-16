"""
LangGraph workflow for DocuMind AI agent.

Graph topology:
  User Query → Router → [simple_qa | compare | summarize | report] → Response

Each node is a pure function operating on AgentState (TypedDict).
The router classifies intent and routes to the appropriate sub-graph.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from loguru import logger

from src.agent.memory import LongTermMemory, ShortTermMemory
from src.agent.intents import ANSWER_MODES, cue_intent
from src.agent.tools import ALL_TOOLS
from src.config import DOMAIN_NAME, DOMAIN_SCOPE, DOMAIN_TOPICS, get_settings
from src.langfuse_otel import (
    end_trace,
    non_fatal,
    record_generation,
    record_span,
    start_trace,
    tracing_active,
)
from src.rag.generator import (
    _cited_sources, _merge_verified, generate_answer, recorded_verified_sources,
    reset_verified_sources, start_verified_sources, stream_answer, trace_answer,
)
from src.rag.grader import grade_chunks
from src.ingestion.manifest import corpus_earliest_point_in_time
from src.rag.context import (
    PUBLIC_CONTEXT,
    degraded_flags,
    mark_degraded,
    reset_current_context,
    reset_degraded,
    set_current_context,
    start_degraded,
)
from src.rag.retriever import chunk_ref, nodes_to_chunks, retrieve_direct_chroma, trace_retrieval
from src.rag.temporal import is_in_force, is_out_of_range, today_iso, versions_in_force

# Hard cap on retrieval retries — bounds the only cycle in the graph so
# genuinely out-of-corpus questions still terminate instead of looping.
# 1 lần thử lại, không phải 2: mỗi vòng grade->reformulate->retrieve tốn 2 lượt gọi
# Gemini, mà free tier chặn theo phút và code chủ động NGỦ chờ quota — đo 2026-09-19:
# 5 truy vấn liên tiếp, độ trễ leo 7.5s -> 80s, riêng một lượt grade mất 64.5s.
MAX_RETRIES = 1

# LangSmith tracing — optional; no-ops gracefully if langsmith not installed
# or LANGCHAIN_TRACING_V2 is not set.
try:
    from langsmith import traceable as _traceable  # type: ignore
    _LANGSMITH_AVAILABLE = True
except ImportError:
    # Fallback: identity decorator when langsmith is not installed
    def _traceable(**kwargs):
        def decorator(fn):
            return fn
        return decorator
    _LANGSMITH_AVAILABLE = False


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    original_query: str
    intent: Literal[
        "simple_qa", "compare", "summarize", "report", "compliance_check", "unknown", "smalltalk",
        "out_of_scope", "false_premise", "version_compare", "eligibility", "table_lookup", "calculate",
    ]
    # Nhãn phạm vi LLM gán ở contextualize_node (_SCOPE_LABELS); None = LLM không quyết được.
    scope: str | None
    retrieved_chunks: list
    answer: str
    sources: list
    used_llm: str
    session_id: str
    latency_ms: int
    error: str | None
    steps: list  # [{label, detail, ms}] — visible reasoning steps for UI
    retry_count: int
    tried_queries: list
    grade: Literal["relevant", "irrelevant", "unknown"]
    grade_reason: str
    compliance_result: dict | None
    # Vì sao router ra intent đó: smalltalk / keyword / short_query /
    # legal_term_no_digit (luật nhanh) hay llm / llm_invalid / llm_error / no_api_key.
    route_source: str
    # temporal-retrieval: mốc thời điểm tra cứu (ISO) + cờ nằm ngoài khoảng
    # thời gian corpus phủ được. Cả hai luôn có mặt trong state.
    as_of_date: str
    time_out_of_range: bool
    # Identity envelope (tenant + ACL labels + as_of) carried to the retriever.
    # Named retrieval_ctx, not ctx: run_agent already binds `ctx` to the trace.
    retrieval_ctx: object | None


# ── LLM Setup ─────────────────────────────────────────────────────────────────

def _get_llm():
    """Return a LangChain-compatible LLM bound with tools."""
    settings = get_settings()

    if settings.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            google_api_key=settings.google_api_key,
            temperature=0.1,
        )
        return llm.bind_tools(ALL_TOOLS)

    raise RuntimeError("No LLM API key configured. Set GOOGLE_API_KEY.")


# Đường tắt 0ms CHỈ cho tin nhắn toàn bộ là lời chào/cảm ơn/tạm biệt/xác nhận — dạng đóng,
# khớp cả câu. Mọi phán đoán ngữ nghĩa (ngoài phạm vi, muốn tâm sự, hỏi danh tính...) do LLM
# quyết ở _normalize_query: regex mở kiểu "tâm sự"/"buồn chán" từng chặn nhầm câu hỏi luật thật
# ("tôi muốn tâm sự chuyện bị nợ lương") và vẫn để lọt câu ngoài phạm vi (LESSONS 2026-11-13).
_CONV_PATTERNS = {
    "greeting": re.compile(
        r"^\s*(chao|chào|hi|hello|hey|alo|xin chào|xin chao|good morning|good afternoon)[\s\w]{0,20}[.!?]*\s*$",
        re.IGNORECASE,
    ),
    "thanks": re.compile(
        r"^\s*(cảm ơn|cam on|thanks?|thank you)[\s\w]{0,20}[.!?]*\s*$",
        re.IGNORECASE,
    ),
    "farewell": re.compile(
        r"^\s*(bye|tạm biệt|tam biet|hẹn gặp lại|bye bye)[\s\w]{0,20}[.!?]*\s*$",
        re.IGNORECASE,
    ),
    "ack": re.compile(
        r"^\s*(ok|oke|okay|được rồi|rõ rồi|hiểu rồi|nhất trí)[\s\w]{0,15}[.!?]*\s*$",
        re.IGNORECASE,
    ),
}

_CONVERSATIONAL_RESPONSES = {
    "chat_first": (
        "Dạ được chứ bạn! Nghiên cứu hay làm việc mãi nhiều khi cũng căng thẳng, trò chuyện một chút cho thư thả nhé. "
        "Hôm nay của bạn thế nào? Khi nào bạn sẵn sàng tra cứu hay có câu hỏi gì về công việc, chế độ lao động, bảo hiểm thì cứ nhắn tôi nhé!"
    ),
    "greeting": (
        f"Chào bạn! Rất vui được gặp bạn. Tôi là DocuMind AI — trợ lý tra cứu {DOMAIN_NAME}.\n\n"
        "Hôm nay bạn cần tôi hỗ trợ tìm hiểu quy định nào hay có tình huống lao động nào cần giải đáp không?"
    ),
    "identity": (
        f"Tôi là DocuMind AI — trợ lý pháp lý AI chuyên sâu về {DOMAIN_NAME} ({DOMAIN_SCOPE}).\n\n"
        "Tôi được phát triển để giúp người lao động và doanh nghiệp tra cứu nhanh chóng, chính xác các quy định trong Bộ luật Lao động, "
        "Luật Bảo hiểm xã hội, Luật Việc làm cùng các Nghị định, Thông tư hướng dẫn hiện hành, luôn kèm trích dẫn điều khoản cụ thể."
    ),
    "capability": (
        f"Tôi có thể hỗ trợ bạn các tác vụ pháp lý về {DOMAIN_NAME}:\n\n"
        "- **Tra cứu quy định**: Hợp đồng lao động, thử việc, tiền lương, thời giờ làm việc & làm thêm giờ, nghỉ phép, kỷ luật, trợ cấp thôi việc...\n"
        "- **Chế độ bảo hiểm**: Thai sản, ốm đau, tai nạn lao động, hưu trí, bảo hiểm thất nghiệp, BHXH một lần...\n"
        "- **Kiểm định tuân thủ**: Đánh giá các tình huống cụ thể (ví dụ: 'công ty thử việc 3 tháng cho nhân viên văn phòng có đúng luật không?').\n"
        "- **Tra cứu theo thời điểm**: Tra cứu chính xác quy định áp dụng tại một mốc thời gian cụ thể (theo luật cũ hay luật mới).\n\n"
        "Bạn có thể đặt câu hỏi bằng ngôn ngữ tự nhiên, tôi sẽ tìm kiếm và trích dẫn điều khoản chính xác cho bạn!"
    ),
    "thanks": (
        "Không có gì đâu bạn! Rất vui được hỗ trợ bạn. Nếu bạn còn bất kỳ thắc mắc nào về pháp luật lao động hoặc bảo hiểm xã hội, cứ nhắn tôi nhé. Chúc bạn một ngày tốt lành!"
    ),
    "farewell": (
        "Tạm biệt bạn! Chúc bạn làm việc hiệu quả và nhiều niềm vui. Hẹn gặp lại bạn khi cần tra cứu pháp luật nhé!"
    ),
    "ack": (
        "Dạ vâng! Khi nào bạn cần tra cứu hoặc giải đáp tình huống pháp lý nào, cứ gửi câu hỏi cho tôi nhé."
    ),
    "wellbeing": (
        "Tôi là trợ lý AI nên luôn tràn đầy năng lượng và sẵn sàng hỗ trợ bạn bất cứ lúc nào! Cảm ơn bạn đã hỏi thăm nhé. Hôm nay của bạn thế nào?"
    ),
}

_OUT_OF_SCOPE_ANSWER = (
    f"Xin lỗi, chuyện này nằm ngoài phạm vi của tôi — DocuMind AI chỉ tra cứu {DOMAIN_NAME} "
    f"({DOMAIN_SCOPE}).\n\n"
    f"Nếu chuyện của bạn có dính tới công việc ({DOMAIN_TOPICS}...), hãy kể thêm — "
    "tôi sẽ tìm quy định áp dụng cho bạn."
)

_SCOPE_LABELS = {"in_scope", "out_of_scope", *_CONVERSATIONAL_RESPONSES}


def scope_answer(scope: str | None) -> str | None:
    """Câu trả lời soạn sẵn cho nhãn không cần tra cứu; None = đi tiếp vào RAG."""
    if scope == "out_of_scope":
        return _OUT_OF_SCOPE_ANSWER
    return _CONVERSATIONAL_RESPONSES.get(scope or "")


def get_conversational_response(query: str) -> str | None:
    """Đường tắt regex cho tin nhắn chỉ gồm lời chào/cảm ơn/tạm biệt/xác nhận. None = để LLM quyết."""
    q = query.strip()
    if not q or _has_legal_term(q):
        return None
    for key, pattern in _CONV_PATTERNS.items():
        if pattern.search(q):
            return _CONVERSATIONAL_RESPONSES[key]
    return None


_ROUTER_PROMPT = f"""Phân loại ý định câu hỏi sau vào MỘT trong các loại:
- simple_qa: câu hỏi đơn giản, tra cứu một quy định
- compare: so sánh hai văn bản hoặc hai quy định khác nhau
- summarize: yêu cầu tóm tắt một văn bản
- report: yêu cầu tạo báo cáo PDF hoặc tổng hợp nhiều văn bản
- compliance_check: kiểm tra một tình huống cụ thể có đáp ứng điều kiện/quy định hay không (ví dụ: "công ty cho làm thêm 250 giờ/năm có đúng luật không?", "thử việc 3 tháng cho vị trí kế toán có hợp lệ không?")
- false_premise: câu hỏi chứa tiền đề có khả năng TRÁI luật và cần đính chính trước khi trả lời (ví dụ: "công ty được phạt tiền nhân viên đi muộn bao nhiêu?", "phải làm đủ 24 tháng mới được nghỉ phép đúng không?")
- version_compare: so sánh quy định giữa hai PHIÊN BẢN của cùng văn bản/điều, hoặc hỏi thay đổi từ một mốc (ví dụ: "điều kiện hưởng lương hưu thay đổi gì từ 1/7/2025?", "luật cũ và luật mới khác nhau thế nào?")
- eligibility: hỏi quyền lợi của chính người hỏi, cần xét từng điều kiện được hưởng (ví dụ: "tôi đóng 16 năm, đủ tuổi rồi có được hưởng lương hưu không?")
- table_lookup: hỏi đúng một con số trong bảng số liệu — mức lương tối thiểu một vùng, tuổi nghỉ hưu của một giới/tại một năm (ví dụ: "lương tối thiểu vùng II hiện nay là bao nhiêu?", "lao động nữ nghỉ hưu năm 2030 thì bao nhiêu tuổi?")
- calculate: bài toán tính số tiền trợ cấp/tiền lương từ dữ kiện người hỏi nêu — số năm làm việc, số tháng đóng BHTN, mức lương (ví dụ: "làm 10 năm, đóng BHTN 5 năm, lương bình quân 12 triệu thì trợ cấp thôi việc bao nhiêu?", "lương chính thức 10 triệu thì lương thử việc tối thiểu là bao nhiêu?")
- smalltalk: chào hỏi, cảm ơn, làm quen, giải trí, trò chuyện thân thiện ngoài lề
- unknown: không liên quan đến {DOMAIN_NAME}

Chỉ trả về một từ duy nhất (không giải thích)."""


# ── Nodes ──────────────────────────────────────────────────────────────────────

_NORMALIZE_PROMPT = f"""Bạn là bước đọc đầu vào của trợ lý tra cứu {DOMAIN_NAME} ({DOMAIN_SCOPE}; chủ đề: {DOMAIN_TOPICS}).

Lịch sử hội thoại:
{{history_block}}

Tin nhắn mới nhất: {{query}}

Làm hai việc:
1. "query": viết lại tin nhắn mới nhất thành câu độc lập, viết có dấu tiếng Việt (giữ nguyên chữ số và từ viết tắt như BHXH, BHTN, NĐ-CP, QH14). Chỉ nối với chủ đề trong lịch sử khi tin nhắn KHÔNG có chủ đề riêng ("còn vùng II thì sao", "khoản 2 thì sao"); có danh từ chủ đề riêng thì là câu độc lập dù mở đầu bằng "vậy/còn". Không thêm thông tin bịa.
2. "scope": đúng MỘT nhãn:
   - "in_scope": cần biết quy định thuộc phạm vi trên — KỂ CẢ khi lẫn chuyện riêng/cảm xúc ("buồn vì bị đuổi việc lúc đang mang thai", "chia tay xong nghỉ việc thì có trợ cấp thất nghiệp không"), và khi phân vân.
   - "out_of_scope": cần tư vấn ngoài phạm vi (tình cảm, sức khoẻ, tâm lý, học tập, giải trí, thuế, hình sự, đất đai, hôn nhân...) và KHÔNG có ý nào về lao động, việc làm, bảo hiểm xã hội.
   - "greeting" chào hỏi | "thanks" cảm ơn | "farewell" tạm biệt | "ack" xác nhận ("ok", "rõ rồi").
   - "identity" hỏi bạn là ai | "capability" hỏi bạn làm được gì, cách dùng.
   - "chat_first" muốn trò chuyện/tâm sự trước, chưa nêu chuyện cụ thể | "wellbeing" hỏi thăm bạn.

Chỉ trả về JSON một dòng, không giải thích: {{{{"query": "...", "scope": "..."}}}}"""

# Bước này nằm trên critical path trước truy hồi. Trước đây timeout chung 20s × 3 cặp — một lượt WS
# đứng 40s ở "Hiểu câu hỏi" (2026-11-13). Không đặt quá ngắn: timeout = cooldown cả model 120s mọi
# key; 6s thì lượt gọi "nguội" của flash-lite (8–10s, đo 2026-11-13) tắt cổng phạm vi 2 phút liền.
_NORMALIZE_TIMEOUT_S = 12
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _build_history_from_messages(state: AgentState) -> list[dict]:
    """Shared by contextualize_node and answer_node: LangGraph messages minus
    the current turn (last HumanMessage), capped to the last 3 turns."""
    raw_messages = state.get("messages", [])
    history: list[dict] = []
    for msg in raw_messages[:-1]:
        role = "user" if getattr(msg, "type", "") == "human" else "assistant"
        content = getattr(msg, "content", "")
        if content:
            history.append({"role": role, "content": str(content)[:800]})
    return history[-6:]


# Câu hỏi gõ không dấu ("Ty le dong BHXH bat buoc cua nguoi lao dong la bao
# nhieu?") trượt cả hai nhánh retrieval: BM25 không khớp token nào, dense
# embedding cũng lệch — đo được 4 chunk lấy về nhưng generator vẫn abstain.
# Trước đây dấu chỉ được khôi phục TÌNH CỜ, khi câu hỏi có lịch sử hội thoại nên
# đi qua _contextualize_query; lượt đầu tiên thì không.
_VN_DIACRITIC_RE = re.compile(
    "[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)

_RESTORE_DIACRITICS_PROMPT = """Thêm dấu tiếng Việt cho câu hỏi sau. Giữ nguyên thứ tự \
và số lượng từ, giữ nguyên chữ số và từ viết tắt (BHXH, BHTN, ND-CP, QH14...).
Chỉ trả về câu đã thêm dấu, không giải thích.

Câu hỏi: {query}"""


def _needs_diacritics(query: str) -> bool:
    """True khi câu hỏi viết không dấu. Yêu cầu ≥3 từ để không đụng vào chuỗi
    ngắn ('test') hay số hiệu văn bản ('45/2019/QH14') — những thứ mà thêm dấu
    chỉ làm hỏng."""
    return len(query.split()) >= 3 and not _VN_DIACRITIC_RE.search(query)


def _parse_normalized(raw: str) -> tuple[str, str | None] | None:
    match = _JSON_OBJ_RE.search(raw or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    scope = str(data.get("scope") or "").strip()
    return str(data.get("query") or "").strip().strip('"'), scope if scope in _SCOPE_LABELS else None


def _normalize_query(query: str, history: list[dict]) -> tuple[str, str | None]:
    """MỘT lời gọi LLM: (câu hỏi độc lập có dấu, nhãn phạm vi).

    LLM là bên quyết định phạm vi. LLM hỏng/quá giờ/trả rác → (câu gốc, None): không chặn gì
    ở đây, cổng cosine sau truy hồi (generator) quyết thay — hệ thống không mặc định trả lời
    khi không còn ai phán đoán.
    """
    history_block = "\n".join(
        f"{'Người dùng' if m['role'] == 'user' else 'Trợ lý'}: {m['content'][:300]}" for m in history
    ) or "(không có)"
    try:
        from src.rag.generator import gemini_generate

        s = get_settings()
        # Model nhanh trước, model sinh câu trả lời làm dự phòng: một lần 503/timeout đưa model vào
        # cooldown 120s trên MỌI key — chỉ một model thì cổng phạm vi tắt cả 2 phút (đo 2026-11-13).
        models = list(dict.fromkeys(
            m.strip() for m in f"{s.gemini_judge_models},{s.gemini_generation_models}".split(",") if m.strip()
        ))
        raw = gemini_generate(
            _NORMALIZE_PROMPT.format(history_block=history_block, query=query),
            models=models or None,
            log_input=f"Câu hỏi: {query}\n\nLịch sử:\n{history_block}",
            timeout=_NORMALIZE_TIMEOUT_S,
            name="normalize-query",
        )
    except Exception as exc:
        logger.warning("normalize-query LLM unavailable — scope decided by cosine gate: {}", exc)
        return query, None

    parsed = _parse_normalized(raw)
    if parsed is None:
        logger.warning("normalize-query: unparseable LLM output {!r}", (raw or "")[:120])
        return query, None
    rewritten, scope = parsed
    if not history and (
        not _needs_diacritics(query) or abs(len(rewritten.split()) - len(query.split())) > 1
    ):
        # Lượt đầu: chỉ nhận câu viết lại khi nó THÊM DẤU, không diễn giải lại — câu gốc có dấu
        # là thứ truy hồi đã được đo trên gold set.
        rewritten = query
    return rewritten or query, scope


# Người dùng hỏi bằng từ dân dã ("rút tiền BHXH"), văn bản viết thuật ngữ
# ("hưởng bảo hiểm xã hội một lần"). BM25 khớp nhầm "rút tiền ký quỹ", dense lệch
# sang "thời điểm hưởng lương hưu" → Điều 70 Luật 41/2024 không lọt top-8 và
# generator từ chối đúng quy trình. Chỉ NỐI THÊM thuật ngữ, không thay câu gốc.
# ponytail: bảng tay, thêm dòng khi log có câu trượt vì lệch từ ngữ.
_LEGAL_TERM_EXPANSIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\brút\b.*\b(bhxh|bảo hiểm xã hội|bảo hiểm)\b|\b(bhxh|bảo hiểm xã hội)\b.*\brút\b", re.I),
     "hưởng bảo hiểm xã hội một lần"),
    (re.compile(r"\bbhxh\b", re.I), "bảo hiểm xã hội"),
    (re.compile(r"\bbhtn\b", re.I), "bảo hiểm thất nghiệp"),
    (re.compile(r"\bbhyt\b", re.I), "bảo hiểm y tế"),
    (re.compile(r"\bnghỉ (đẻ|sinh)\b", re.I), "chế độ thai sản"),
    (re.compile(r"\bđuổi việc\b", re.I), "sa thải đơn phương chấm dứt hợp đồng lao động"),
]


def _expand_legal_terms(query: str) -> str:
    extra = [term for pat, term in _LEGAL_TERM_EXPANSIONS
             if pat.search(query) and term.lower() not in query.lower()]
    return f"{query} ({'; '.join(extra)})" if extra else query


def contextualize_node(state: AgentState) -> dict:
    """Một lời gọi LLM: viết lại câu hỏi phụ thuộc ngữ cảnh / thêm dấu, và gán nhãn phạm vi
    (router_node dùng nhãn này). Lời chào nguyên câu đi đường tắt regex, không gọi LLM."""
    t0 = time.time()
    original = state["query"]
    if get_conversational_response(original):
        return {"tried_queries": [original]}

    history = _build_history_from_messages(state)
    query, scope = _normalize_query(original, history)
    ms = int((time.time() - t0) * 1000)
    if query == original:
        return {"tried_queries": [query], "scope": scope}

    logger.info("Chuẩn hoá câu hỏi: '{}' -> '{}'", original[:60], query[:60])
    step = {
        "label": "Diễn giải câu hỏi theo ngữ cảnh" if history else "Khôi phục dấu tiếng Việt",
        "detail": query,
        "ms": ms,
    }
    return {
        "query": query,
        "scope": scope,
        "tried_queries": [query],
        "steps": (state.get("steps") or []) + [step],
    }


def fast_route(query: str) -> tuple[str, str]:
    """Phần định tuyến KHÔNG gọi LLM: (intent từ từ khoá/cue, tên đường tắt).
    Đường tắt rỗng = router LLM mới quyết (intent trả về chỉ là dự phòng khi LLM lỗi).
    Tách riêng để eval/route_eval.py đo đúng code router đang chạy, không bản sao."""
    keyword_intent = _keyword_classify(query)
    fast_path = (
        "cue" if keyword_intent in ANSWER_MODES
        else "keyword" if keyword_intent != "simple_qa"
        else "short_query" if len(query.split()) <= 6
        else "legal_term_no_digit" if _is_plain_legal_question(query)
        else ""
    )
    return keyword_intent, fast_path


def router_node(state: AgentState) -> dict:
    """Classify query intent."""
    t0 = time.time()
    settings = get_settings()
    query = state["query"]

    conv_answer = get_conversational_response(query)
    if conv_answer:
        return {
            "intent": "smalltalk",
            "route_source": "smalltalk",
            "answer": conv_answer,
            "sources": [],
            "retrieved_chunks": [],
            "used_llm": "none",
            "steps": (state.get("steps") or []) + [
                {"label": "Phân loại câu hỏi", "detail": "Giao tiếp thân thiện — không cần tra cứu", "ms": 0}
            ],
        }

    scope = state.get("scope")
    canned = scope_answer(scope)
    if canned:
        oos = scope == "out_of_scope"
        return {
            "intent": "out_of_scope" if oos else "smalltalk",
            "route_source": f"scope:{scope}",
            "answer": canned,
            "sources": [],
            "retrieved_chunks": [],
            "used_llm": "none",
            "steps": (state.get("steps") or []) + [{
                "label": "Phân loại câu hỏi",
                "detail": "Ngoài phạm vi — không tra cứu" if oos else "Giao tiếp thân thiện — không cần tra cứu",
                "ms": 0,
            }],
        }

    keyword_intent, fast_path = fast_route(query)
    if fast_path:
        logger.info("Router (fast-path {}): {} | '{}'", fast_path, keyword_intent, query[:60])
        intent, route = keyword_intent, fast_path
    else:
        route = "llm"
        try:
            if settings.google_api_key:
                from src.rag.generator import gemini_generate

                judge_models = [m.strip() for m in settings.gemini_judge_models.split(",") if m.strip()]
                intent_raw = gemini_generate(
                    f"{_ROUTER_PROMPT}\n\nCâu hỏi: {query}",
                    models=judge_models or None,
                    log_input=query,
                    name="route-intent",
                ).strip().lower()
            else:
                intent_raw, route = keyword_intent, "no_api_key"
        except Exception as exc:
            logger.warning("Router LLM failed, using keyword classify: {}", exc)
            intent_raw, route = keyword_intent, "llm_error"

        valid = {"simple_qa", "compare", "summarize", "report", "compliance_check", "unknown", "smalltalk",
                 "false_premise", "version_compare", "eligibility", "table_lookup", "calculate"}
        if intent_raw in valid:
            intent = intent_raw
        else:
            intent, route = "simple_qa", "llm_invalid"

    _INTENT_LABEL = {
        "simple_qa": "Tra cứu quy định",
        "compare": "So sánh văn bản",
        "summarize": "Tóm tắt văn bản",
        "report": "Tạo báo cáo",
        "compliance_check": "Kiểm định tuân thủ",
        "false_premise": "Kiểm tra tiền đề câu hỏi",
        "version_compare": "So sánh phiên bản quy định",
        "eligibility": "Xét điều kiện hưởng",
        "table_lookup": "Tra bảng số liệu",
        "calculate": "Tính trợ cấp/tiền lương",
        "unknown": "Câu hỏi ngoài phạm vi",
        "smalltalk": "Giao tiếp thân thiện",
    }
    ms = int((time.time() - t0) * 1000)
    logger.info("Query classified as: {} | '{}'", intent, query[:60])
    steps = state.get("steps") or []

    if intent == "smalltalk":
        return {
            "intent": "smalltalk",
            "route_source": route,
            "answer": _CONVERSATIONAL_RESPONSES["greeting"],
            "sources": [],
            "retrieved_chunks": [],
            "used_llm": "gemini" if route == "llm" else "none",
            "steps": steps + [{"label": "Phân loại câu hỏi", "detail": "Giao tiếp thân thiện — không cần tra cứu", "ms": ms}],
        }
    return {
        "intent": intent,
        "route_source": route,
        "steps": steps + [{"label": "Phân loại câu hỏi", "detail": _INTENT_LABEL.get(intent, intent), "ms": ms}],
    }


# Hỏi tình huống của doanh nghiệp có VI PHẠM không. Bản cũ ("có được", "có bị", "quá"...) bắt 7/195
# câu tra cứu thường có chữ số (năm luật, số tháng đóng, "không quá 10 tháng"): xem EVALUATION.md mục 7.
_COMPLIANCE_PHRASES = ("có vi phạm", "vi phạm quy định", "có đúng luật", "đúng quy định", "hợp pháp",
                       "trái pháp luật", "trái luật", "vượt quá")
_COMPLIANCE_NUMBER_RE = re.compile(r"\d")
# "Công ty trả 4.000.000 đồng ... có được không?": chủ thể doanh nghiệp + số tiền/% + "có được" là kiểm định
# ngưỡng; thiếu một trong ba thì "có được" thường chỉ là hỏi quyền lợi/điều kiện (đã đo, mục 7).
_COMPLIANCE_COMPANY_AMOUNT_RE = re.compile(
    r"(?=.*\b(?:công ty|doanh nghiệp|người sử dụng lao động|đơn vị)\b)(?=.*\d[\d.,]*\s*(?:đồng|vnđ|vnd|%|triệu|nghìn))(?=.*\bcó được\b)", re.S)


# Câu có thuật ngữ lao động/BHXH rõ ràng mà _keyword_classify không bắt được intent
# đặc biệt nào → tra cứu thường, khỏi hỏi router LLM. Router LLM chỉ đổi được đường
# đi khi phát hiện compare/summarize/report/compliance mà từ khoá bỏ sót; "unknown"
# vẫn đi retrieve như simple_qa. Chủ đề lấy từ DOMAIN_TOPICS (nguồn sự thật phạm vi).
_LEGAL_TERMS = tuple(t.strip() for t in DOMAIN_TOPICS.split(",") if t.strip()) + (
    "điều", "khoản", "luật", "nghị định", "thông tư", "lương tối thiểu", "thử việc",
    "bhxh", "bhtn", "người lao động", "người sử dụng lao động", "thai sản", "ốm đau",
)


def _has_legal_term(query: str) -> bool:
    q = query.lower()
    return any(t in q for t in _LEGAL_TERMS)


def _is_plain_legal_question(query: str) -> bool:
    """Có thuật ngữ lao động và KHÔNG có chữ số → tra cứu thường, bỏ router LLM.

    Chữ số giữ lại cho router: kiểm định tuân thủ (compliance_check, phán ✅/❌) luôn
    xoay quanh một con số ("25% ... có đúng không?"). Đo baseline (reports/
    agent_budget_before.json): router LLM còn xếp nhầm câu có/không không số
    ("có được ép... không?") vào compliance_check — bỏ router ở đó không mất gì.
    """
    return _has_legal_term(query) and not _COMPLIANCE_NUMBER_RE.search(query)


def _keyword_classify(query: str) -> str:
    cue = cue_intent(query)
    q = query.lower()
    # Tình huống có số + hỏi vi phạm đứng trước table_lookup (số tiền trong câu là dữ kiện, không phải ô bảng).
    if cue == "table_lookup" and any(p in q for p in _COMPLIANCE_PHRASES) and _COMPLIANCE_NUMBER_RE.search(q):
        return "compliance_check"
    if cue:
        return cue
    if any(w in q for w in ["so sánh", "khác nhau", "giống nhau", "phân biệt"]):
        return "compare"
    if any(w in q for w in ["tóm tắt", "tóm lược", "nội dung chính"]):
        return "summarize"
    if any(w in q for w in ["báo cáo", "xuất pdf", "tổng hợp"]):
        return "report"
    # Conservative fast-path: only fires when the query both contains an
    # eligibility phrase AND a number — avoids stealing generic Q&A.
    if any(p in q for p in _COMPLIANCE_PHRASES) and _COMPLIANCE_NUMBER_RE.search(q):
        return "compliance_check"
    if _COMPLIANCE_COMPANY_AMOUNT_RE.search(q):
        return "compliance_check"
    return "simple_qa"


def retrieve_node(state: AgentState) -> dict:
    """Run hybrid retrieval for any intent that needs context."""
    import src.rag.retriever as r_module

    t0 = time.time()  # fix: must be defined before try/except
    t0_dt = datetime.now(timezone.utc)
    query = _expand_legal_terms(state["query"])

    try:
        retriever = getattr(r_module, "_active_retriever", None)
        if retriever is None:
            logger.warning("No active retriever found, returning empty chunks")
            return {"retrieved_chunks": [], "sources": []}

        # retrieve_node runs in a thread (via LangGraph's run_in_executor),
        # so we use the synchronous retrieve() method to avoid nested event loops.
        # If only aretrieve() exists, use asyncio.run() which creates a fresh loop
        # in the worker thread (safe because threads don't have a running loop).
        rctx = state.get("retrieval_ctx")
        if rctx is not None:
            # Access-controlled path: dense pre-filters in the store, sparse is
            # screened before fusion. Never falls back to the unfiltered
            # singleton — an ACL that degrades to "everything" under load is worse
            # than an error, because nothing upstream would notice.
            from src.rag.retriever import retrieve_with_context

            chunks = retrieve_with_context(query, rctx)
            path = "hybrid"
            if not chunks:
                chunks = retrieve_direct_chroma(query, ctx=rctx)
                path = "direct"
            ms = int((time.time() - t0) * 1000)
            detail = f"Tìm thấy {len(chunks)} đoạn (tenant={rctx.tenant_id}, mốc {rctx.effective_as_of})"
            trace_retrieval(query, chunks, path, rctx, t0_dt)
            steps = state.get("steps") or []
            return {
                "retrieved_chunks": chunks,
                "steps": steps + [{"label": "Tìm kiếm tài liệu", "detail": detail, "ms": ms}],
            }

        if hasattr(retriever, "retrieve"):
            nodes = retriever.retrieve(query)
        elif hasattr(retriever, "aretrieve"):
            # asyncio.run() would fail here if there's already a running loop (FastAPI/LangGraph).
            # Use nest_asyncio if available, otherwise fall back to a new thread.
            import asyncio
            try:
                import nest_asyncio  # type: ignore
                nest_asyncio.apply()
                loop = asyncio.get_event_loop()
                nodes = loop.run_until_complete(retriever.aretrieve(query))
            except ImportError:
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    nodes = ex.submit(asyncio.run, retriever.aretrieve(query)).result()
        else:
            nodes = retriever.retrieve(query)

        chunks = nodes_to_chunks(nodes)
        path = "hybrid"
        if not chunks:
            logger.warning("Retriever returned no chunks, trying direct Chroma fallback")
            chunks = retrieve_direct_chroma(query, ctx=state.get("retrieval_ctx"))
            path = "direct"

        ms = int((time.time() - t0) * 1000)
        seen: dict[str, int] = {}
        for c in chunks:
            key = c.metadata.get("so_hieu") or c.metadata.get("title", "?")
            seen[key] = seen.get(key, 0) + 1
        doc_summary = ", ".join(f"{k} ({v} đoạn)" for k, v in list(seen.items())[:3])
        detail = f"Tìm thấy {len(chunks)} đoạn" + (f" — {doc_summary}" if doc_summary else "")
        trace_retrieval(query, chunks, path, state.get("retrieval_ctx"), t0_dt)

        steps = state.get("steps") or []
        return {
            "retrieved_chunks": chunks,
            "steps": steps + [{"label": "Tìm kiếm tài liệu", "detail": detail, "ms": ms}],
        }

    except Exception as exc:
        logger.error("retrieve_node failed: {}", exc)
        mark_degraded("retriever_error")
        chunks = retrieve_direct_chroma(query, ctx=state.get("retrieval_ctx"))
        ms = int((time.time() - t0) * 1000)
        detail = f"Fallback ({type(exc).__name__}): {len(chunks)} đoạn"
        trace_retrieval(query, chunks, f"error_fallback:{type(exc).__name__}", state.get("retrieval_ctx"), t0_dt)
        steps = state.get("steps") or []
        return {
            "retrieved_chunks": chunks,
            "error": str(exc) if not chunks else None,
            # Kèm loại lỗi: khi fallback vẫn ra chunks thì "error" ở trên là None,
            # nên đây là dấu vết DUY NHẤT cho biết retriever chính đã hỏng.
            "steps": steps + [{
                "label": "Tìm kiếm tài liệu",
                "detail": detail,
                "ms": ms,
            }],
        }


@non_fatal
def _trace_temporal_filter(chunks: list, filtered: list, as_of: str, started_at: datetime) -> None:
    """Đoạn nào bị loại và vì sao: hết hiệu lực tại as_of, hay trùng điều với bản mới hơn."""
    if not tracing_active():
        return
    kept = {id(c) for c in filtered}
    record_span("temporal-filter", "span", {"as_of": as_of, "in": len(chunks)}, {
        "kept": len(filtered),
        "dropped": [
            {**chunk_ref(c.metadata),
             "reason": "out_of_force" if not is_in_force(c.metadata, as_of) else "superseded"}
            for c in chunks if id(c) not in kept
        ],
    }, started_at, datetime.now(timezone.utc))


def temporal_filter_node(state: AgentState) -> dict:
    """Keep only the clause versions in force at `as_of_date`.

    Sits between `do_retrieve` and `do_grade` so retrieval itself (fusion,
    rerank) stays untouched — the boundary set in SPEC-temporal-retrieval.
    """
    t0 = time.time()
    t0_dt = datetime.now(timezone.utc)
    chunks = state.get("retrieved_chunks") or []
    as_of = state.get("as_of_date") or today_iso()
    earliest = corpus_earliest_point_in_time()

    if is_out_of_range(as_of, earliest):
        # Before the corpus starts there is no lawful basis to answer from.
        # Drop the chunks rather than let the generator answer a 2010 question
        # with today's law; the flag tells it to state the coverage limit.
        record_span("temporal-filter", "span", {"as_of": as_of, "in": len(chunks)},
                    {"kept": 0, "reason": f"before_corpus (corpus từ {earliest})"},
                    t0_dt, datetime.now(timezone.utc))
        ms = int((time.time() - t0) * 1000)
        steps = state.get("steps") or []
        logger.info("as_of_date {} is before corpus coverage ({})", as_of, earliest)
        return {
            "retrieved_chunks": [],
            "time_out_of_range": True,
            "steps": steps + [{
                "label": "Lọc theo hiệu lực",
                "detail": f"Mốc {as_of} nằm trước phạm vi corpus (từ {earliest})",
                "ms": ms,
            }],
        }

    filtered = versions_in_force(chunks, as_of)
    _trace_temporal_filter(chunks, filtered, as_of, t0_dt)
    ms = int((time.time() - t0) * 1000)
    steps = state.get("steps") or []
    detail = f"Đang tra theo mốc {as_of} — giữ {len(filtered)}/{len(chunks)} đoạn"
    return {
        "retrieved_chunks": filtered,
        "time_out_of_range": False,
        "steps": steps + [{"label": "Lọc theo hiệu lực", "detail": detail, "ms": ms}],
    }


def research_node(state: AgentState) -> dict:
    """Agentic RAG: LLM đọc các đoạn đã lọc hiệu lực rồi quyết định đủ hay tìm thêm (src/agent/research.py).
    Chỉ ở lượt truy hồi đầu — lượt sau reformulate đã là một lần "tìm lại" rồi."""
    if state.get("retry_count", 0) > 0 or state.get("time_out_of_range"):
        return {"steps": state.get("steps") or []}  # LangGraph: node phải ghi ít nhất một khoá
    from src.agent.research import research
    from src.rag.context import RetrievalContext

    ctx = state.get("retrieval_ctx") or RetrievalContext(as_of_date=state.get("as_of_date") or None)
    chunks, steps = research(
        state["query"], state.get("retrieved_chunks") or [], ctx,
        force_versions=state.get("intent") == "version_compare",
    )
    return {"retrieved_chunks": chunks, "steps": (state.get("steps") or []) + steps}


def grade_node(state: AgentState) -> dict:
    """Assess whether retrieved chunks are actually relevant to the query."""
    t0 = time.time()
    chunks = state.get("retrieved_chunks", [])
    result = grade_chunks(state["query"], chunks)
    ms = int((time.time() - t0) * 1000)
    steps = state.get("steps") or []
    return {
        "grade": "relevant" if result["relevant"] else "irrelevant",
        "grade_reason": result["reason"],
        "steps": steps + [{"label": "Đánh giá độ liên quan", "detail": result["reason"], "ms": ms}],
    }


_REFORMULATE_PROMPT = """Câu hỏi gốc: {query}
Các cách hỏi đã thử (không lặp lại): {tried}

Viết lại câu hỏi trên bằng từ khóa/thuật ngữ khác (ưu tiên thuật ngữ pháp lý, Điều/Khoản) \
nhưng giữ nguyên ý nghĩa, để tìm kiếm dễ khớp với văn bản quy định hơn. Chỉ trả về câu hỏi \
viết lại, không giải thích."""

_STOPWORDS = {"là", "của", "và", "có", "được", "cho", "trong", "một", "các", "những", "này"}


def _cheap_reformulate(query: str, tried: list[str]) -> str:
    """Deterministic fallback rewrite when the LLM reformulation call fails —
    strips common stopwords so the retriever sees a different token set."""
    words = [w for w in query.split() if w.lower() not in _STOPWORDS]
    rewritten = " ".join(words) or query
    if rewritten in tried:
        rewritten = query  # nothing left to vary — retry with original as last resort
    return rewritten


def reformulate_node(state: AgentState) -> dict:
    """Rewrite the query with different keywords before retrying retrieval."""
    t0 = time.time()
    query = state["query"]
    tried = state.get("tried_queries", [])
    settings = get_settings()

    new_query = None
    try:
        if settings.google_api_key:
            from src.rag.generator import gemini_generate

            candidate = (gemini_generate(
                _REFORMULATE_PROMPT.format(query=query, tried="; ".join(tried)),
                log_input=f"Gốc: {query} | Đã thử: {'; '.join(tried) or '(chưa thử lần nào)'}",
                name="reformulate-query",
            ) or "").strip().strip('"')
            if candidate and candidate not in tried:
                new_query = candidate
    except Exception as exc:
        logger.warning("reformulate_node LLM failed, using cheap rewrite: {}", exc)

    if not new_query:
        new_query = _cheap_reformulate(query, tried)

    ms = int((time.time() - t0) * 1000)
    steps = state.get("steps") or []
    return {
        "query": new_query,
        "retry_count": state.get("retry_count", 0) + 1,
        "tried_queries": tried + [new_query],
        "steps": steps + [{"label": "Tìm lại với truy vấn khác", "detail": new_query, "ms": ms}],
    }


def answer_node(state: AgentState) -> dict:
    """Generate answer with citations from retrieved chunks."""
    t0 = time.time()
    chunks = state.get("retrieved_chunks", [])
    history = _build_history_from_messages(state)
    mode = _answer_mode(state)

    result = generate_answer(
        state["query"],
        chunks,
        history=history or None,
        as_of_date=state.get("as_of_date") or "",
        time_out_of_range=bool(state.get("time_out_of_range")),
        earliest_covered=corpus_earliest_point_in_time(),
        # Khối bảng/phép tính dựng từ câu GỐC: truy vấn đã bị reformulate mất dữ kiện
        # ("đóng BHTN 5 năm" → "Cách tính tiền trợ cấp theo Điều 46").
        block_query=state.get("original_query") or state["query"],
        **({"answer_mode": mode} if mode else {}),
    )
    latency = int((time.time() - t0) * 1000)

    llm_label = {"gemini": "Gemini", "fpt": "FPT AI", "llm_unavailable": "Không có LLM",
                 "none": "Không cần LLM"}.get(
        result["used_llm"], result["used_llm"]
    )
    steps = state.get("steps") or []
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "used_llm": result["used_llm"],
        "latency_ms": latency,
        "messages": [AIMessage(content=result["answer"])],
        "steps": steps + [{"label": "Tổng hợp câu trả lời", "detail": llm_label, "ms": latency}],
    }


async def answer_node_async(state: AgentState) -> dict:
    """Async version — collects full streamed answer before returning.

    Unlike the sync answer_node, stream_answer only yields raw tokens (no
    citation/provider metadata), so sources must be recovered here the same
    way generate_answer does it: parse the finished answer's [N] markers
    against chunks. Without this, an answer with real inline citations came
    back with sources=[] — the UI had text saying "[1]" but no source card
    to click, once _fallback_to_retrieval_answer started actually reaching
    this path with real chunks instead of always hitting the empty-chunks
    abstain."""
    t0 = time.time()
    chunks = state.get("retrieved_chunks", [])
    mode = _answer_mode(state)
    parts = []
    verified_token = start_verified_sources()
    try:
        async for token in stream_answer(
            state["query"], chunks, as_of_date=state.get("as_of_date") or "",
            block_query=state.get("original_query") or state["query"],
            **({"answer_mode": mode} if mode else {}),
        ):
            parts.append(token)
    finally:
        verified = recorded_verified_sources()
        reset_verified_sources(verified_token)
    answer = "".join(parts)
    latency = int((time.time() - t0) * 1000)

    return {
        "answer": answer,
        "sources": _merge_verified(_cited_sources(answer, chunks), verified),
        "latency_ms": latency,
        "messages": [AIMessage(content=answer)],
    }


async def _fallback_to_retrieval_answer(state: AgentState) -> dict:
    """Shared graceful-degrade path for compare/summarize/report/compliance_check
    when their specialized tool finds nothing usable. These intents route
    around do_retrieve in the graph (route_by_intent only sends simple_qa/
    unknown there), so state["retrieved_chunks"] is always empty at this
    point — calling answer_node_async(state) directly always hit the
    zero-chunks abstain immediately, regardless of whether the corpus
    actually had an answer. Run retrieval first so the fallback is real."""
    import asyncio

    retrieve_result = await asyncio.to_thread(retrieve_node, state)
    state = {**state, **retrieve_result}
    answer_result = await answer_node_async(state)
    # Merge retrieve_result into the returned state update too, not just pass
    # it to answer_node_async — otherwise the graph's final retrieved_chunks
    # stays empty, which zeroes chunk_count in the API response and silently
    # disables guardrails.validate_citations (it bails out whenever
    # chunk_count <= 0), even though the answer above is genuinely cited.
    return {**retrieve_result, **answer_result}


def _parse_compare_args(query: str) -> tuple[str, str, str]:
    """
    Extract (doc_a, doc_b, aspect) from a comparison query.
    Heuristic: look for 'và'/'with'/'vs' between two document identifiers.
    Falls back to (query, query, query) so compare_documents still gets called
    but with the full query — better than passing identical nonsense before.
    """
    import re
    # Pattern: "so sánh QĐ-740 và TT-747 về lãi suất"
    m = re.search(
        r"(QĐ-\w+|QĐ\s*\d+|TT-\w+|TT\s*\d+|NĐ-\w+|\d{2,4}/\w+[-/]\w+)",
        query, re.IGNORECASE
    )
    parts = re.split(r"\s+(?:và|with|vs\.?)\s+", query, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        doc_a = parts[0].strip()
        # aspect is everything after the second doc token (e.g., "về lãi suất")
        right = parts[1].strip()
        aspect_match = re.split(r"\s+(?:về|on|regarding)\s+", right, maxsplit=1, flags=re.IGNORECASE)
        doc_b = aspect_match[0].strip()
        aspect = aspect_match[1].strip() if len(aspect_match) > 1 else ""
        return doc_a, doc_b, aspect or query
    # No clear split found — use full query for both sides; compare_documents
    # will retrieve from the same corpus but the prompt will still be coherent
    return query, query, query


async def compare_node(state: AgentState) -> dict:
    """Retrieve extra context for compare intent."""
    from src.agent.tools import compare_documents

    query = state["query"]
    doc_a, doc_b, aspect = _parse_compare_args(query)
    logger.info("compare_node: doc_a='{}', doc_b='{}', aspect='{}'", doc_a[:40], doc_b[:40], aspect[:40])
    try:
        result = await compare_documents.ainvoke({
            "doc_a": doc_a,
            "doc_b": doc_b,
            "aspect": aspect,
        })
        return {
            "answer": result,
            "messages": [AIMessage(content=result)],
        }
    except Exception as exc:
        logger.error("compare_node failed: {}", exc)
        return await _fallback_to_retrieval_answer(state)


async def summarize_node(state: AgentState) -> dict:
    """Summarize document."""
    from src.agent.tools import summarize_document

    query = state["query"]
    try:
        result = await summarize_document.ainvoke({"doc_title": query, "focus": ""})
        return {
            "answer": result,
            "messages": [AIMessage(content=result)],
        }
    except Exception as exc:
        logger.error("summarize_node failed: {}", exc)
        return await _fallback_to_retrieval_answer(state)


_COMPLIANCE_VERDICT_PREFIX = {
    "pass": "✅ **Đạt điều kiện.**",
    "fail": "❌ **Không đạt điều kiện.**",
}


def _render_compliance_answer(result: dict) -> str:
    verdict = result.get("verdict")
    if verdict in ("pass", "fail"):
        prefix = _COMPLIANCE_VERDICT_PREFIX[verdict]
        citation = result.get("citation") or {}
        source_line = f"\n\n**Nguồn:** {citation.get('so_hieu', '')} — {citation.get('dieu_khoan', '')}"
        return f"{prefix} {result.get('explanation', '')}{source_line}"
    if verdict == "insufficient_info":
        return result.get("explanation", "Không đủ thông tin để kết luận.")
    return ""


def compliance_sources(result: dict) -> list[dict]:
    """Nguồn của phán quyết tuân thủ (1 điều khoản tiêu chí). Dùng chung REST và WS."""
    citation = result.get("citation") or {}
    if not (result.get("matched") and citation):
        return []
    return [{
        "index": 1,
        "title": citation.get("title", ""),
        "so_hieu": citation.get("so_hieu", ""),
        "dieu_header": citation.get("dieu_khoan", ""),
        "source_url": citation.get("source_url", ""),
        "score": 1.0,
    }]


async def compliance_check_node(state: AgentState) -> dict:
    """Match the situation against the hand-curated criteria table
    (data/compliance/criteria.json) and return a pass/fail verdict with
    citation. Falls back to the normal retrieve→answer flow when no
    criterion matches or the situation lacks a usable number — same
    graceful-degrade pattern as compare_node/summarize_node/report_node."""
    t0 = time.time()
    t0_dt = datetime.now(timezone.utc)
    from src.rag.compliance import check_compliance

    try:
        result = check_compliance(state["query"], as_of_date=state.get("as_of_date") or None)
    except Exception as exc:
        logger.error("compliance_check_node failed: {}", exc)
        record_span("compliance-check", "tool", state["query"],
                    {"error": f"{type(exc).__name__}: {exc}", "next": "rag_fallback"},
                    t0_dt, datetime.now(timezone.utc), level="ERROR")
        return await _fallback_to_retrieval_answer(state)

    fallback = result["verdict"] in ("no_match", "insufficient_info")
    # Mọi nhánh, kể cả khi rơi về RAG: tiêu chí nào khớp, khớp bằng từ khoá nào hay
    # embedding, trích được số nào — thiếu mấy thứ này thì một ✅/❌ sai không lần ra được.
    record_span("compliance-check", "tool", state["query"], {
        **{k: result.get(k) for k in ("verdict", "criterion_id", "match", "extracted_value", "citation")},
        "next": "rag_fallback" if fallback else "verdict",
    }, t0_dt, datetime.now(timezone.utc))
    if fallback:
        # no_match: no curated criterion matches this situation at all.
        # insufficient_info: a criterion matched by keyword (e.g. "lãi suất")
        # but no number was extractable — this also fires on genuinely
        # out-of-corpus questions, since match_criteria only checks keyword
        # overlap, not whether the question is even in-scope. In both cases
        # normal RAG has a better shot: it can either answer a legitimate
        # no-number question (e.g. "điều kiện hưởng trợ cấp thất nghiệp là gì?" doesn't
        # need a number) or correctly refuse via the system prompt's own
        # out-of-corpus rule — better than this node's generic "vui lòng nêu
        # rõ con số" message either way.
        return await _fallback_to_retrieval_answer(state)

    answer = _render_compliance_answer(result)
    ms = int((time.time() - t0) * 1000)
    steps = state.get("steps") or []
    sources = compliance_sources(result)
    return {
        "answer": answer,
        "sources": sources,
        "used_llm": "compliance_rule_engine",
        "compliance_result": result,
        "latency_ms": ms,
        "messages": [AIMessage(content=answer)],
        "steps": steps + [{"label": "Kiểm định tuân thủ", "detail": result["verdict"], "ms": ms}],
    }


async def report_node(state: AgentState) -> dict:
    """Generate PDF report."""
    from src.agent.tools import generate_pdf_report

    query = state["query"]
    try:
        result = await generate_pdf_report.ainvoke({
            "title": f"Báo cáo: {query[:60]}",
            "query": query,
        })
        return {
            "answer": result,
            "messages": [AIMessage(content=result)],
        }
    except Exception as exc:
        logger.error("report_node failed: {}", exc)
        return await _fallback_to_retrieval_answer(state)


def persist_node(state: AgentState) -> dict:
    """Log query to SQLite for long-term memory."""
    try:
        mem = LongTermMemory()
        mem.log_query(
            session_id=state.get("session_id", "default"),
            query=state.get("original_query") or state["query"],
            answer_snippet=state.get("answer", "")[:200],
            latency_ms=state.get("latency_ms", 0),
            used_llm=state.get("used_llm", "unknown"),
        )
    except Exception as exc:
        logger.warning("persist_node failed (non-fatal): {}", exc)
    # LangGraph requires at least one key returned — pass error through unchanged.
    return {"error": state.get("error")}


# ── Routing function ───────────────────────────────────────────────────────────

def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent", "simple_qa")
    # "unknown" still goes through retrieval — better to attempt an answer than silently fail.
    # The generator will say "Tôi không tìm thấy quy định này" if context is irrelevant.
    mapping = {
        "simple_qa": "do_retrieve",
        "compare": "do_compare",
        "summarize": "do_summarize",
        "report": "do_report",
        "compliance_check": "do_compliance",
        "false_premise": "do_retrieve",
        "version_compare": "do_retrieve",
        "eligibility": "do_retrieve",
        "table_lookup": "do_retrieve",
        "calculate": "do_retrieve",
        "unknown": "do_retrieve",
        "smalltalk": "do_persist",   # đã có câu trả lời, không cần retrieval
        "out_of_scope": "do_persist",
    }
    return mapping.get(intent, "do_retrieve")


def route_after_grade(state: AgentState) -> str:
    """Cycle back to retrieval with a reformulated query if chunks graded
    irrelevant, up to MAX_RETRIES — otherwise proceed to answer (the
    generator's own score threshold will abstain gracefully if context is
    still weak after exhausting retries)."""
    if state.get("grade") == "relevant":
        return "do_answer"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "do_answer"
    return "do_reformulate"


def _answer_mode(state: AgentState) -> str | None:
    """Khuôn trả lời đặc biệt (đính chính / so phiên bản / checklist) cho intent tương ứng."""
    intent = state.get("intent")
    return intent if intent in ANSWER_MODES else None


# ── Graph Builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    g = StateGraph(AgentState)

    # Node names must not conflict with AgentState keys.
    # "answer", "sources", "query" etc. are state keys — use prefixed names.
    g.add_node("do_contextualize", contextualize_node)
    g.add_node("router", router_node)
    g.add_node("do_retrieve", retrieve_node)
    g.add_node("do_temporal_filter", temporal_filter_node)
    g.add_node("do_research", research_node)
    g.add_node("do_grade", grade_node)
    g.add_node("do_reformulate", reformulate_node)
    g.add_node("do_answer", answer_node)
    g.add_node("do_compare", compare_node)
    g.add_node("do_summarize", summarize_node)
    g.add_node("do_report", report_node)
    g.add_node("do_compliance", compliance_check_node)
    g.add_node("do_persist", persist_node)

    g.add_edge(START, "do_contextualize")
    g.add_edge("do_contextualize", "router")
    g.add_conditional_edges("router", route_by_intent)
    g.add_edge("do_retrieve", "do_temporal_filter")
    g.add_edge("do_temporal_filter", "do_research")
    g.add_edge("do_research", "do_grade")
    g.add_conditional_edges(
        "do_grade", route_after_grade, {"do_answer": "do_answer", "do_reformulate": "do_reformulate"}
    )
    g.add_edge("do_reformulate", "do_retrieve")
    g.add_edge("do_answer", "do_persist")
    g.add_edge("do_compare", "do_persist")
    g.add_edge("do_summarize", "do_persist")
    g.add_edge("do_report", "do_persist")
    g.add_edge("do_compliance", "do_persist")
    g.add_edge("do_persist", END)

    return g.compile()


# Singleton compiled graph — built lazily
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
        logger.info("LangGraph compiled successfully")
    return _graph


@_traceable(
    name="documind-agent",
    run_type="chain",
    tags=["rag", "langgraph", "legal-qa"],
)
async def run_agent(
    query: str,
    session_id: str = "default",
    history: list[dict] | None = None,
    as_of_date: str | None = None,
    retrieval_ctx=None,
) -> AgentState:
    """Main entry point for agent invocation.

    Decorated with @traceable so every invocation is visible in LangSmith as
    a top-level run named 'documind-agent', containing all child LLM calls
    (router classification, answer generation) and tool invocations.
    """
    graph = get_graph()

    # Thiếu as_of_date = tra theo quy định hiện hành hôm nay.
    as_of = (as_of_date or "").strip() or today_iso()

    messages = [HumanMessage(content=query)]
    if history:
        messages = [
            HumanMessage(content=m["content"]) if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in history[-6:]  # last 3 turns
        ] + messages

    initial_state: AgentState = {
        "messages": messages,
        "query": query,
        "original_query": query,
        "intent": "simple_qa",
        "retrieved_chunks": [],
        "answer": "",
        "sources": [],
        "used_llm": "",
        "session_id": session_id,
        "latency_ms": 0,
        "error": None,
        "steps": [],
        "retry_count": 0,
        "tried_queries": [query],
        "grade": "unknown",
        "grade_reason": "",
        "compliance_result": None,
        "route_source": "",
        "as_of_date": as_of,
        "time_out_of_range": is_out_of_range(as_of, corpus_earliest_point_in_time()),
        # as_of always comes from the parameter, never from the caller's context:
        # one source of truth, so the date the filter uses and the date the
        # generator cites can never drift apart.
        "retrieval_ctx": replace(retrieval_ctx or PUBLIC_CONTEXT, as_of_date=as_of),
    }

    ctx, token = start_trace(
        "documind-agent-query", session_id=session_id,
        tags=["legal-qa", f"env:{get_settings().environment}"],
    )
    result: AgentState | dict = {}
    # Also published as ambient context so LLM-invoked tools (search_legal_docs)
    # filter identically to the graph's own retrieve node.
    ctx_token = set_current_context(initial_state["retrieval_ctx"])
    degraded_token = start_degraded()
    try:
        result = await graph.ainvoke(initial_state)
    finally:
        degraded = degraded_flags()
        reset_degraded(degraded_token)
        reset_current_context(ctx_token)
        audit_flags: list[str] = []
        if result.get("answer") and result.get("intent") not in ("smalltalk", "out_of_scope"):
            # Người dùng thực sự thấy căn cứ nào — ghi TRƯỚC end_trace (còn trong trace).
            audit_flags = trace_answer(result["answer"], result.get("sources") or [], {
                "used_llm": result.get("used_llm", ""),
                "chunks": len(result.get("retrieved_chunks") or []),
            }) or []
        end_trace(
            ctx, token, "documind-agent-query", query,
            result.get("answer", ""),
            extra_tags=[f"feature:{result.get('intent', 'unknown')}"]
            + ([f"route:{result['route_source']}"] if result.get("route_source") else [])
            + [f"degraded:{f}" for f in degraded]
            # Mốc tra cứu phải đọc được ngay trên trace, kèm nguồn: client gửi
            # (eval/gold set gán sẵn) hay mặc định hôm nay — không thì một mốc
            # 2024 trong prompt trông như bug chọn ngày.
            + [f"as_of:{as_of}", f"as_of_src:{'request' if (as_of_date or '').strip() else 'today'}"]
            + audit_flags,
        )
    if degraded:
        logger.warning("DEGRADED answer session={} flags={}", session_id, degraded)
    result["degraded"] = degraded
    return result
