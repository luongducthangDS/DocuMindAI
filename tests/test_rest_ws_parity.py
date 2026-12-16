"""Parity REST (LangGraph run_agent) vs WS (đường stream riêng): cùng câu hỏi + cùng truy hồi + LLM giả
→ cùng câu trả lời và cùng `sources`. Offline; bước đệm trước khi gộp WS vào LangGraph (docs/TASKS.md).
Giả ở ranh giới LLM/truy hồi, không giả các node của đồ thị hay stream_answer."""
import json
import uuid
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.rag.retriever import RetrievedChunk

ANSWER = "Mức lương tối thiểu vùng I là 5.310.000 đồng [1]. Bản cũ không còn áp dụng [2]."


def _chunk(so_hieu: str, dieu: str, eff_from: str, eff_to: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        text=f"{dieu} của {so_hieu}: nội dung.", score=0.9, dense_score=0.9,
        metadata={"title": f"Văn bản {so_hieu}", "so_hieu": so_hieu, "dieu_header": dieu,
                  "source_url": f"https://example.test/{so_hieu}", "effective_from": eff_from,
                  "effective_to": eff_to, "doc_id": so_hieu},
    )


def _run_both(chunks: list, answer: str, query: str = "Quy định chung về thời giờ làm việc ra sao?",
              as_of: str = "2026-03-01") -> tuple[dict, dict]:
    from src.api.routes import query as query_route
    from src.rag import generator

    async def noop():
        return None

    async def fake_raw(q, ch, as_of_date=None, answer_mode=None, block_query=None):
        yield answer

    def identity_research(q, ch, ctx, **kw):
        return ch, []

    app = FastAPI()
    app.include_router(query_route.router)
    import src.rag.retriever as r_module
    with patch("src.api.main.ensure_rag_initialized", noop), \
         patch.object(r_module, "_active_retriever", object(), create=True), \
         patch("src.agent.graph._normalize_query", side_effect=lambda q, _h: (q, "in_scope")), \
         patch("src.rag.retriever.retrieve_with_context", return_value=list(chunks)), \
         patch("src.agent.research.research", identity_research), \
         patch("src.agent.graph.grade_chunks", return_value={"relevant": True, "reason": "test"}), \
         patch.object(generator, "_call_gemini", return_value=answer), \
         patch.object(generator, "_stream_answer_raw", fake_raw):
        client = TestClient(app)
        sid = f"t-{uuid.uuid4().hex[:12]}"
        r = client.post("/api/v1/query", json={"query": query, "session_id": sid, "as_of_date": as_of})
        assert r.status_code == 200, r.text
        rest = r.json()
        tokens = []
        with client.websocket_connect(f"/api/v1/ws/{sid}x") as ws:
            ws.send_json({"query": query, "as_of_date": as_of})
            while True:
                text = ws.receive().get("text")
                if text and text.startswith('{"done"'):
                    ws_done = json.loads(text)
                    break
                tokens.append(text)
    return rest, {"answer": "".join(tokens), **ws_done}


def test_same_sources_and_answer_for_cited_answer():
    chunks = [_chunk("293/2025/NĐ-CP", "Điều 3", "2026-01-01"), _chunk("74/2024/NĐ-CP", "Điều 3", "2024-07-01")]
    rest, ws = _run_both(chunks, ANSWER)
    assert rest["answer"] == ws["answer"]
    assert [s["index"] for s in rest["sources"]] == [s["index"] for s in ws["sources"]] == [1, 2]
    assert [s["dieu_header"] for s in rest["sources"]] == [s["dieu_header"] for s in ws["sources"]]
    assert [s["title"] for s in rest["sources"]] == [s["title"] for s in ws["sources"]]


def test_same_empty_sources_when_answer_cites_nothing():
    chunks = [_chunk("293/2025/NĐ-CP", "Điều 3", "2026-01-01")]
    rest, ws = _run_both(chunks, "Tôi không tìm thấy quy định này.")
    assert rest["answer"] == ws["answer"]
    assert rest["sources"] == ws["sources"] == []


def test_expired_chunk_is_dropped_on_both_paths():
    expired = _chunk("74/2024/NĐ-CP", "Điều 3", "2024-07-01", "2026-01-01")
    current = _chunk("293/2025/NĐ-CP", "Điều 3", "2026-01-01")
    rest, ws = _run_both([expired, current], "Vùng I: 5.310.000 đồng [1].")
    assert [s["title"] for s in rest["sources"]] == [s["title"] for s in ws["sources"]] == ["Văn bản 293/2025/NĐ-CP"]


def test_irrelevant_grade_triggers_one_reformulate_retry_on_ws():
    """WS phải có vòng grade→reformulate như REST: grade 'không liên quan' → tìm lại đúng 1 lần (MAX_RETRIES)."""
    from src.api.routes import query as query_route
    from src.rag import generator

    async def noop():
        return None

    seen_queries: list[str] = []

    def fake_retrieve(q, ctx):
        seen_queries.append(q)
        return [_chunk("293/2025/NĐ-CP", "Điều 3", "2026-01-01")]

    async def fake_raw(q, ch, as_of_date=None, answer_mode=None, block_query=None):
        yield "Trả lời [1]."

    grades = iter([{"relevant": False, "reason": "lệch"}, {"relevant": False, "reason": "vẫn lệch"}])
    app = FastAPI()
    app.include_router(query_route.router)
    with patch("src.api.main.ensure_rag_initialized", noop), \
         patch("src.agent.graph._normalize_query", side_effect=lambda q, _h: (q, "in_scope")), \
         patch("src.rag.retriever.retrieve_with_context", side_effect=fake_retrieve), \
         patch("src.agent.research.research", lambda q, ch, ctx, **kw: (ch, [])), \
         patch("src.agent.graph.grade_chunks", side_effect=lambda q, c: next(grades)), \
         patch("src.agent.graph.reformulate_node", lambda s: {
             "query": "truy vấn viết lại", "retry_count": s["retry_count"] + 1,
             "tried_queries": ["truy vấn viết lại"], "steps": []}), \
         patch.object(generator, "_stream_answer_raw", fake_raw):
        client = TestClient(app)
        with client.websocket_connect(f"/api/v1/ws/t-{uuid.uuid4().hex[:12]}") as ws:
            ws.send_json({"query": "Mức lương tối thiểu vùng I?", "as_of_date": "2026-03-01"})
            while True:
                text = ws.receive().get("text")
                if text and text.startswith('{"done"'):
                    break
    assert len(seen_queries) == 2 and "truy vấn viết lại" in seen_queries[1]


def test_compliance_verdict_same_on_rest_and_ws_without_llm(tmp_path):
    """compliance_check (từ khoá + số) ra cùng ✅/❌ + nguồn trên WS và REST; không gọi truy hồi/LLM sinh."""
    import shutil
    from pathlib import Path

    from src.api.routes import query as query_route
    from src.rag import compliance

    dest = tmp_path / "data" / "compliance"  # conftest trỏ DATA_DIR vào tmp_path/data
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "data" / "compliance" / "criteria.json", dest)
    compliance.load_criteria.cache_clear()

    async def noop():
        return None

    q = "Công ty trả lương 4.000.000 đồng một tháng cho người làm vùng I có được không?"
    app = FastAPI()
    app.include_router(query_route.router)
    with patch("src.api.main.ensure_rag_initialized", noop), \
         patch("src.agent.graph._normalize_query", side_effect=lambda qq, _h: (qq, "in_scope")), \
         patch("src.rag.retriever.retrieve_with_context", side_effect=AssertionError("không được truy hồi")):
        client = TestClient(app)
        sid = f"t-{uuid.uuid4().hex[:12]}"
        rest = client.post("/api/v1/query", json={"query": q, "session_id": sid}).json()
        tokens = []
        with client.websocket_connect(f"/api/v1/ws/{sid}x") as ws:
            ws.send_json({"query": q})
            while True:
                text = ws.receive().get("text")
                if text and text.startswith('{"done"'):
                    done = json.loads(text)
                    break
                tokens.append(text)
    assert "".join(tokens) == rest["answer"] and rest["answer"].startswith("❌")
    keys = ("index", "title", "dieu_header", "source_url")  # REST thêm field mặc định của schema
    assert [{k: x[k] for k in keys} for x in done["sources"]] == [{k: x[k] for k in keys} for x in rest["sources"]]
    assert len(done["sources"]) == 1
    compliance.load_criteria.cache_clear()


@pytest.mark.parametrize("query,intent_node", [
    ("Tóm tắt Bộ luật Lao động 2019", "summarize_node"),
    ("So sánh thử việc và học nghề", "compare_node"),
])
def test_tool_intents_run_graph_node_on_ws_with_turn_context(query, intent_node):
    """compare/summarize (từ khoá) trên WS chạy đúng node của REST, không đi RAG thường; as_of của lượt
    được đặt vào ngữ cảnh ambient lúc node chạy; không truy hồi/sinh qua đường stream."""
    from src.api.routes import query as query_route
    from src.rag.context import current_context

    async def noop():
        return None

    seen = {}

    async def fake_node(state):
        seen["query"], seen["as_of"] = state["query"], current_context().as_of_date
        return {"answer": "Kết quả từ công cụ.", "sources": []}

    fake_node.__name__ = intent_node
    app = FastAPI()
    app.include_router(query_route.router)
    with patch("src.api.main.ensure_rag_initialized", noop), \
         patch("src.agent.graph._normalize_query", side_effect=lambda q, _h: (q, "in_scope")), \
         patch(f"src.agent.graph.{intent_node}", fake_node), \
         patch("src.rag.retriever.retrieve_with_context", side_effect=AssertionError("không được truy hồi")):
        client = TestClient(app)
        with client.websocket_connect(f"/api/v1/ws/t-{uuid.uuid4().hex[:12]}") as ws:
            ws.send_json({"query": query, "as_of_date": "2026-03-01"})
            tokens = []
            while True:
                text = ws.receive().get("text")
                if text and text.startswith('{"done"'):
                    done = json.loads(text)
                    break
                tokens.append(text)
    assert "".join(tokens) == "Kết quả từ công cụ." and done["sources"] == []
    assert seen == {"query": query, "as_of": "2026-03-01"}


def test_ws_asks_router_llm_when_fast_route_unsure():
    """Câu không có cue/từ khoá/thuật ngữ → fast_route bỏ trống → WS gọi router LLM như REST;
    LLM nói 'compare' thì WS chạy compare_node. Có fast path thì KHÔNG gọi LLM."""
    from src.api.routes import query as query_route
    from src.config import get_settings

    async def noop():
        return None

    calls: list[str] = []

    async def fake_node(state):
        return {"answer": "Kết quả so sánh.", "sources": []}

    fake_node.__name__ = "compare_node"

    def fake_llm(prompt, **kw):
        calls.append(kw.get("name", ""))
        return "compare"

    q = "Hai chế độ nghỉ này đối chiếu với nhau thì ra sao hả bạn ơi"  # >6 từ, không cue/thuật ngữ
    app = FastAPI()
    app.include_router(query_route.router)
    with patch("src.api.main.ensure_rag_initialized", noop), \
         patch.object(get_settings(), "google_api_key", "fake", create=True), \
         patch("src.agent.graph._normalize_query", side_effect=lambda q, _h: (q, "in_scope")), \
         patch("src.rag.generator.gemini_generate", fake_llm), \
         patch("src.agent.graph.compare_node", fake_node), \
         patch("src.rag.retriever.retrieve_with_context", side_effect=AssertionError("không được truy hồi")):
        client = TestClient(app)
        with client.websocket_connect(f"/api/v1/ws/t-{uuid.uuid4().hex[:12]}") as ws:
            ws.send_json({"query": q})
            tokens = []
            while True:
                text = ws.receive().get("text")
                if text and text.startswith('{"done"'):
                    break
                tokens.append(text)
    assert calls == ["route-intent"] and "".join(tokens) == "Kết quả so sánh."
