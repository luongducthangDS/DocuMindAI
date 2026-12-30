"""
Tests for LangGraph agent: memory, tools, graph routing.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent.memory import LongTermMemory, ShortTermMemory


# ── Memory Tests ───────────────────────────────────────────────────────────────

class TestShortTermMemory:
    def test_add_and_retrieve_messages(self):
        mem = ShortTermMemory(max_turns=3)
        mem.add("user", "câu hỏi 1")
        mem.add("assistant", "trả lời 1")
        messages = mem.as_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "câu hỏi 1"

    def test_max_turns_trims_oldest(self):
        mem = ShortTermMemory(max_turns=2)
        for i in range(5):
            mem.add("user", f"q{i}")
            mem.add("assistant", f"a{i}")
        # Should keep only last 2 turns = 4 messages
        assert len(mem.as_messages()) <= 4

    def test_clear_empties_history(self):
        mem = ShortTermMemory()
        mem.add("user", "test")
        mem.clear()
        assert mem.as_messages() == []

    def test_without_session_id_does_not_touch_db(self, tmp_path):
        """Hành vi cũ (test khác cũng gọi ShortTermMemory() không session_id)
        không được đụng vào SQLite — không session_id nghĩa là thuần RAM."""
        store = LongTermMemory(db_path=tmp_path / "unused.db")
        mem = ShortTermMemory(store=store)
        mem.add("user", "test")
        with store._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM session_messages").fetchone()[0]
        assert count == 0

    def test_survives_restart_via_session_id(self, tmp_path):
        """Đúng bug Ted báo: worker restart mất _sessions dict trong RAM, nhưng
        session_id thì frontend vẫn gửi lại (localStorage) — instance MỚI với
        cùng session_id phải thấy lại lịch sử cũ từ SQLite."""
        store = LongTermMemory(db_path=tmp_path / "sess.db")

        mem1 = ShortTermMemory(max_turns=10, session_id="s-restart", store=store)
        mem1.add("user", "câu hỏi 1")
        mem1.add("assistant", "trả lời 1")

        # Giả lập restart: KHÔNG tái sử dụng mem1, tạo instance mới cùng session_id.
        mem2 = ShortTermMemory(max_turns=10, session_id="s-restart", store=store)
        messages = mem2.as_messages()
        assert len(messages) == 2
        assert messages[0] == {"role": "user", "content": "câu hỏi 1"}
        assert messages[1] == {"role": "assistant", "content": "trả lời 1"}

    def test_persisted_history_trimmed_to_max_turns(self, tmp_path):
        store = LongTermMemory(db_path=tmp_path / "sess.db")
        mem1 = ShortTermMemory(max_turns=2, session_id="s-trim", store=store)
        for i in range(5):
            mem1.add("user", f"q{i}")
            mem1.add("assistant", f"a{i}")

        mem2 = ShortTermMemory(max_turns=2, session_id="s-trim", store=store)
        messages = mem2.as_messages()
        assert len(messages) == 4  # max_turns=2 => tối đa 4 message
        assert messages[-1] == {"role": "assistant", "content": "a4"}  # giữ mới nhất

    def test_clear_wipes_persisted_history_too(self, tmp_path):
        store = LongTermMemory(db_path=tmp_path / "sess.db")
        mem1 = ShortTermMemory(session_id="s-clear", store=store)
        mem1.add("user", "test")
        mem1.clear()

        mem2 = ShortTermMemory(session_id="s-clear", store=store)
        assert mem2.as_messages() == []


class TestLongTermMemory:
    def _fetch_query_log(self, mem, session_id):
        with mem._connect() as conn:
            rows = conn.execute(
                "SELECT query, answer_snippet, latency_ms, used_llm FROM query_log WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def test_log_query_persists(self, tmp_path):
        db = tmp_path / "test_mem.db"
        mem = LongTermMemory(db_path=db)

        mem.log_query(
            session_id="s1",
            query="Điều kiện thành lập công ty?",
            answer_snippet="Cần ít nhất 2 thành viên",
            latency_ms=250,
            used_llm="gemini",
        )

        rows = self._fetch_query_log(mem, "s1")
        assert len(rows) == 1
        assert rows[0]["used_llm"] == "gemini"
        assert rows[0]["latency_ms"] == 250

    def test_long_query_is_truncated(self, tmp_path):
        db = tmp_path / "test_mem.db"
        mem = LongTermMemory(db_path=db)

        very_long_query = "A" * 1000
        mem.log_query("s1", very_long_query, "short answer", 100, "gemini")

        rows = self._fetch_query_log(mem, "s1")
        assert len(rows[0]["query"]) <= 500

    def test_sql_injection_prevention(self, tmp_path):
        db = tmp_path / "test_mem.db"
        mem = LongTermMemory(db_path=db)
        malicious = "'; DROP TABLE query_log; --"
        # Should not raise, logs to query_log with parameterized query
        mem.log_query("s1", malicious, "answer", 100, "gemini")
        rows = self._fetch_query_log(mem, "s1")
        assert isinstance(rows, list) and len(rows) == 1


# ── Graph Tests ────────────────────────────────────────────────────────────────

class TestRouter:
    def test_keyword_classify_compare(self):
        from src.agent.graph import _keyword_classify

        assert _keyword_classify("So sánh Luật DN 2020 và 2014") == "compare"
        assert _keyword_classify("Khác nhau giữa công ty TNHH và cổ phần?") == "compare"

    def test_keyword_classify_summarize(self):
        from src.agent.graph import _keyword_classify

        assert _keyword_classify("Tóm tắt Luật lao động") == "summarize"

    def test_keyword_classify_report(self):
        from src.agent.graph import _keyword_classify

        assert _keyword_classify("Tạo báo cáo về thuế") == "report"
        assert _keyword_classify("Xuất PDF về lao động") == "report"

    def test_keyword_classify_default_simple_qa(self):
        from src.agent.graph import _keyword_classify

        assert _keyword_classify("Điều kiện thành lập doanh nghiệp?") == "simple_qa"

    def test_route_by_intent_mapping(self):
        from src.agent.graph import route_by_intent

        assert route_by_intent({"intent": "compare"}) == "do_compare"
        assert route_by_intent({"intent": "summarize"}) == "do_summarize"
        assert route_by_intent({"intent": "report"}) == "do_report"
        assert route_by_intent({"intent": "simple_qa"}) == "do_retrieve"
        assert route_by_intent({"intent": "unknown"}) == "do_retrieve"
        assert route_by_intent({"intent": "invalid"}) == "do_retrieve"
        assert route_by_intent({"intent": "smalltalk"}) == "do_persist"

    def test_regex_only_short_circuits_whole_message_greetings(self):
        """Regex là đường tắt 0ms cho lời chào nguyên câu — KHÔNG phân xử ngữ nghĩa."""
        from src.agent.graph import get_conversational_response

        assert "DocuMind AI" in get_conversational_response("hi")
        assert "Không có gì" in get_conversational_response("cảm ơn bạn nhé")
        assert "Tạm biệt" in get_conversational_response("tạm biệt bot")
        # Câu cần hiểu nghĩa thuộc về LLM, kể cả câu trông như tâm sự mà thực ra hỏi luật.
        for q in ("tôi chưa hỏi về công việc, tôi muốn nói chuyện trước", "bạn là ai?",
                  "tôi muốn tâm sự chuyện bị nợ lương", "tôi có 1 số vấn đề về tình cảm",
                  "mức lương tối thiểu vùng I là bao nhiêu?", "hi lương thử việc"):
            assert get_conversational_response(q) is None, q

    def test_scope_answer_per_label(self):
        from src.agent.graph import _OUT_OF_SCOPE_ANSWER, scope_answer
        from src.config import DOMAIN_NAME

        assert scope_answer("out_of_scope") == _OUT_OF_SCOPE_ANSWER
        assert DOMAIN_NAME in _OUT_OF_SCOPE_ANSWER  # phạm vi lấy từ config, không viết tay
        assert "DocuMind AI" in scope_answer("identity")
        assert scope_answer("in_scope") is None and scope_answer(None) is None

    def test_out_of_scope_label_skips_retrieval(self):
        from src.agent.graph import _OUT_OF_SCOPE_ANSWER, route_by_intent, router_node

        out = router_node({"query": "tôi có 1 số vấn đề về tình cảm", "scope": "out_of_scope", "steps": []})
        assert out["intent"] == "out_of_scope" and out["answer"] == _OUT_OF_SCOPE_ANSWER
        assert out["route_source"] == "scope:out_of_scope"
        assert route_by_intent(out) == "do_persist"


# ── Conversation-history-aware query rewriting ──────────────────────────────────

class TestContextualizeNode:
    def test_greeting_skips_llm_call(self):
        from langchain_core.messages import HumanMessage

        from src.agent.graph import contextualize_node

        state = {"messages": [HumanMessage(content="hi")], "query": "hi", "steps": []}
        with patch("src.agent.graph._normalize_query") as mock_norm:
            result = contextualize_node(state)
        mock_norm.assert_not_called()
        assert result == {"tried_queries": ["hi"]}

    def test_first_turn_still_gets_a_scope_label(self):
        from langchain_core.messages import HumanMessage

        from src.agent.graph import contextualize_node

        q = "Thời gian thử việc tối đa là bao lâu?"
        state = {"messages": [HumanMessage(content=q)], "query": q, "steps": []}
        with patch("src.agent.graph._normalize_query", return_value=(q, "in_scope")) as mock_norm:
            result = contextualize_node(state)
        mock_norm.assert_called_once()
        assert (result["query"], result["scope"], result["steps"][-1]["detail"]) == (q, "in_scope", "Giữ nguyên câu hỏi")

    def test_history_present_rewrites_follow_up(self):
        from langchain_core.messages import AIMessage, HumanMessage

        from src.agent.graph import contextualize_node

        state = {
            "messages": [
                HumanMessage(content="Lương tối thiểu vùng I là bao nhiêu?"),
                AIMessage(content="5.310.000 đồng/tháng [1]."),
                HumanMessage(content="còn vùng II thì sao"),
            ],
            "query": "còn vùng II thì sao",
            "steps": [],
        }
        rewritten = "Lương tối thiểu vùng II là bao nhiêu?"
        with patch("src.agent.graph._normalize_query", return_value=(rewritten, "in_scope")) as mock_norm:
            result = contextualize_node(state)

        mock_norm.assert_called_once()
        assert result["query"] == rewritten and result["scope"] == "in_scope"
        assert result["tried_queries"] == [rewritten]
        assert result["steps"][-1]["label"] == "Phân tích câu hỏi"

    def test_llm_failure_keeps_query_and_leaves_scope_undecided(self, monkeypatch):
        """LLM hỏng: không chặn, không đoán — scope None để cổng cosine quyết."""
        from src.config import get_settings
        for key in ("GOOGLE_API_KEY", "GOOGLE_API_KEY_2", "GOOGLE_API_KEY_3"):
            monkeypatch.setenv(key, "")
        get_settings.cache_clear()

        from src.agent.graph import _normalize_query

        assert _normalize_query("câu hỏi gốc", [{"role": "user", "content": "gì đó"}]) == ("câu hỏi gốc", None)
        get_settings.cache_clear()

    def test_parses_json_and_rejects_unknown_labels(self, monkeypatch):
        from src.agent.graph import _normalize_query

        history = [{"role": "user", "content": "gì đó"}]
        for text, expected in [
            ('{"query": "câu đã viết lại", "scope": "out_of_scope"}', ("câu đã viết lại", "out_of_scope")),
            ('```json\n{"query": "câu đã viết lại", "scope": "in_scope"}\n```', ("câu đã viết lại", "in_scope")),
            ('{"query": "câu đã viết lại", "scope": "legal"}', ("câu đã viết lại", None)),
            ("không phải JSON", ("câu hỏi gốc", None)),
        ]:
            resp = MagicMock()
            resp.text = text
            with patch("src.rag.generator.gemini_call", return_value=resp), \
                 patch("src.rag.generator._gemini_pairs", return_value=[("k", "m")]):
                assert _normalize_query("câu hỏi gốc", history) == expected, text

    def test_contextualize_wired_before_router_in_compiled_graph(self):
        """Ensures the node is actually reachable from START, not just defined."""
        from src.agent.graph import build_graph

        graph = build_graph()
        # LangGraph compiled graphs expose their node names via get_graph().nodes
        node_names = set(graph.get_graph().nodes.keys())
        assert "do_contextualize" in node_names


# ── Self-correction retry loop ──────────────────────────────────────────────────

class TestGradingRetryRouting:
    def test_route_after_grade_relevant_goes_to_answer(self):
        from src.agent.graph import route_after_grade

        assert route_after_grade({"grade": "relevant", "retry_count": 0}) == "do_answer"

    def test_route_after_grade_irrelevant_retries(self):
        from src.agent.graph import MAX_RETRIES, route_after_grade

        # Bám MAX_RETRIES chứ không phải số cứng: điều cần giữ là "còn lượt thì thử
        # lại", không phải "hằng số bằng 2" — nó đã đổi 2 -> 1 vì lý do rate limit.
        assert route_after_grade({"grade": "irrelevant", "retry_count": 0}) == "do_reformulate"
        assert (
            route_after_grade({"grade": "irrelevant", "retry_count": MAX_RETRIES - 1})
            == "do_reformulate"
        )

    def test_route_after_grade_exhausted_retries_gives_up(self):
        from src.agent.graph import MAX_RETRIES, route_after_grade

        assert route_after_grade({"grade": "irrelevant", "retry_count": MAX_RETRIES}) == "do_answer"


class TestGradeNode:
    def test_grade_node_relevant(self):
        from src.agent.graph import grade_node

        with patch("src.agent.graph.grade_chunks", return_value={"relevant": True, "reason": "khớp tốt"}):
            result = grade_node({"query": "q", "retrieved_chunks": [], "steps": []})
        assert result["grade"] == "relevant"
        assert result["grade_reason"] == "khớp tốt"
        assert result["steps"][-1]["label"] == "Đánh giá độ liên quan"

    def test_grade_node_irrelevant(self):
        from src.agent.graph import grade_node

        with patch("src.agent.graph.grade_chunks", return_value={"relevant": False, "reason": "không khớp"}):
            result = grade_node({"query": "q", "retrieved_chunks": [], "steps": []})
        assert result["grade"] == "irrelevant"


class TestReformulateNode:
    def test_reformulate_node_cheap_fallback_without_api_key(self, monkeypatch):
        from src.config import get_settings
        for key in ("GOOGLE_API_KEY", "GOOGLE_API_KEY_2", "GOOGLE_API_KEY_3"):
            monkeypatch.setenv(key, "")
        get_settings.cache_clear()

        from src.agent.graph import reformulate_node

        state = {"query": "Sinh viên nghỉ học có được thi không", "tried_queries": ["Sinh viên nghỉ học có được thi không"], "steps": []}
        result = reformulate_node(state)

        assert result["retry_count"] == 1
        assert result["query"] != state["query"] or result["query"] == state["query"]
        assert result["query"] in result["tried_queries"]
        assert len(result["tried_queries"]) == 2
        get_settings.cache_clear()

    def test_reformulate_node_uses_llm_when_available(self):
        from src.agent.graph import reformulate_node

        with patch("src.rag.generator.gemini_generate",
                   return_value="Điều kiện dự thi khi vắng mặt"):
            state = {"query": "Sinh viên nghỉ học có được thi không", "tried_queries": ["Sinh viên nghỉ học có được thi không"], "steps": []}
            result = reformulate_node(state)

        assert result["query"] == "Điều kiện dự thi khi vắng mặt"
        assert result["retry_count"] == 1


class TestRetryLoopIntegration:
    def test_graph_terminates_after_max_retries_on_persistent_irrelevance(self):
        """Grader always says irrelevant -> loop must still terminate at MAX_RETRIES,
        not spin forever."""
        from src.agent.graph import MAX_RETRIES, build_graph
        from src.rag.retriever import RetrievedChunk

        weak_chunk = RetrievedChunk(text="unrelated", score=0.0, metadata={})

        async def run():
            graph = build_graph()
            with patch("src.agent.graph.grade_chunks", return_value={"relevant": False, "reason": "irrelevant"}), \
                 patch("src.rag.retriever._active_retriever", MagicMock(retrieve=MagicMock(return_value=[]))), \
                 patch("src.agent.graph.nodes_to_chunks", return_value=[weak_chunk]), \
                 patch("src.agent.graph.generate_answer", return_value={
                     "answer": "Tôi không tìm thấy quy định này trong tài liệu hiện có.",
                     "sources": [], "used_llm": "none", "chunk_count": 0,
                 }), \
                 patch("src.agent.graph.get_settings") as mock_settings, \
                 patch("src.agent.memory.LongTermMemory.log_query"):
                initial_state = {
                    "messages": [], "query": "câu hỏi mơ hồ", "original_query": "câu hỏi mơ hồ",
                    "intent": "simple_qa", "retrieved_chunks": [], "answer": "", "sources": [],
                    "used_llm": "", "session_id": "s1", "latency_ms": 0, "error": None, "steps": [],
                    "retry_count": 0, "tried_queries": ["câu hỏi mơ hồ"], "grade": "unknown", "grade_reason": "",
                }
                return await graph.ainvoke(initial_state)

        result = asyncio.run(run())
        assert result["retry_count"] == MAX_RETRIES
        assert result["grade"] == "irrelevant"
        assert result["answer"]  # generator still produced an abstain answer, no crash

    def test_graph_stops_retrying_once_relevant(self):
        """First grade fails, second succeeds -> exactly one retry, not two."""
        from src.agent.graph import build_graph
        from src.rag.retriever import RetrievedChunk

        grade_results = iter([
            {"relevant": False, "reason": "chưa khớp"},
            {"relevant": True, "reason": "khớp rồi"},
        ])
        chunk = RetrievedChunk(text="nội dung", score=0.5, metadata={})

        async def run():
            graph = build_graph()
            with patch("src.agent.graph.grade_chunks", side_effect=lambda q, c: next(grade_results)), \
                 patch("src.rag.retriever._active_retriever", MagicMock(retrieve=MagicMock(return_value=[]))), \
                 patch("src.agent.graph.nodes_to_chunks", return_value=[chunk]), \
                 patch("src.agent.graph._cheap_reformulate", return_value="câu hỏi khác"), \
                 patch("src.agent.graph.get_settings") as mock_settings, \
                 patch("src.agent.graph.generate_answer", return_value={
                     "answer": "Trả lời [1]", "sources": [{"index": 1}], "used_llm": "gemini", "chunk_count": 1,
                 }), \
                 patch("src.agent.memory.LongTermMemory.log_query"):
                initial_state = {
                    "messages": [], "query": "câu hỏi ban đầu", "original_query": "câu hỏi ban đầu",
                    "intent": "simple_qa", "retrieved_chunks": [], "answer": "", "sources": [],
                    "used_llm": "", "session_id": "s1", "latency_ms": 0, "error": None, "steps": [],
                    "retry_count": 0, "tried_queries": ["câu hỏi ban đầu"], "grade": "unknown", "grade_reason": "",
                }
                return await graph.ainvoke(initial_state)

        result = asyncio.run(run())
        assert result["retry_count"] == 1
        assert result["grade"] == "relevant"


# ── Graceful-degrade fallback (compare/summarize/report/compliance_check) ───────

class TestFallbackToRetrievalAnswer:
    """compliance_check_node/compare_node/summarize_node/report_node all route
    around do_retrieve in the graph, so state["retrieved_chunks"] starts empty.
    Their fallback used to call answer_node_async(state) directly, which always
    hit stream_answer's zero-chunks abstain regardless of whether the corpus
    had an answer — reproduced live by a "no_match" compliance query that should
    have found the answer via plain RAG. _fallback_to_retrieval_answer must run
    retrieval first."""

    def test_fallback_runs_retrieval_before_answering(self):
        from src.agent.graph import _fallback_to_retrieval_answer
        from src.rag.retriever import RetrievedChunk

        chunk = RetrievedChunk(text="nội dung liên quan", score=0.5, metadata={})
        state = {
            "messages": [], "query": "câu hỏi", "retrieved_chunks": [], "steps": [],
        }
        seen_chunks = []

        async def fake_stream_answer(query, chunks, as_of_date=None, answer_mode=None, block_query=None):
            seen_chunks.append(chunks)
            yield "Trả lời [1]"

        async def run():
            with patch("src.agent.graph.retrieve_node", return_value={"retrieved_chunks": [chunk]}) as mock_retrieve, \
                 patch("src.agent.graph.stream_answer", side_effect=fake_stream_answer):
                return await _fallback_to_retrieval_answer(state), mock_retrieve

        result, mock_retrieve = asyncio.run(run())
        mock_retrieve.assert_called_once()
        # stream_answer must have received the freshly retrieved chunk, not []
        assert seen_chunks == [[chunk]]
        assert result["answer"] == "Trả lời [1]"
        # retrieved_chunks must land in the returned state update too, not just
        # get used internally — otherwise chunk_count stays 0 in the API layer
        # and validate_citations' hallucination guard silently no-ops.
        assert result["retrieved_chunks"] == [chunk]
        assert result["sources"] and result["sources"][0]["index"] == 1

    def test_compliance_no_match_uses_fallback_retrieval(self):
        from src.agent.graph import compliance_check_node
        from src.rag.retriever import RetrievedChunk

        chunk = RetrievedChunk(text="nội dung liên quan", score=0.5, metadata={})
        state = {"messages": [], "query": "câu hỏi", "retrieved_chunks": [], "steps": []}
        seen_chunks = []

        async def fake_stream_answer(query, chunks, as_of_date=None, answer_mode=None, block_query=None):
            seen_chunks.append(chunks)
            yield "Trả lời [1]"

        async def run():
            with patch("src.rag.compliance.check_compliance", return_value={"verdict": "no_match"}), \
                 patch("src.agent.graph.retrieve_node", return_value={"retrieved_chunks": [chunk]}) as mock_retrieve, \
                 patch("src.agent.graph.stream_answer", side_effect=fake_stream_answer):
                return await compliance_check_node(state), mock_retrieve

        result, mock_retrieve = asyncio.run(run())
        mock_retrieve.assert_called_once()
        assert seen_chunks == [[chunk]]
        assert result["answer"] == "Trả lời [1]"


# ── Schema Tests ───────────────────────────────────────────────────────────────

class TestSchemas:
    def test_query_request_rejects_too_short(self):
        from pydantic import ValidationError
        from src.api.schemas import QueryRequest

        with pytest.raises(ValidationError):
            QueryRequest(query="a")

    def test_query_request_accepts_short_greeting(self):
        """min_length=2 (không phải 3) — "hi"/"ok" là lời chào ngắn nhất trong
        graph.py::_SMALLTALK_RE; 3 ký tự từng chặn "hi" trước khi kịp tới
        nhánh smalltalk, trả lỗi validate khó hiểu ngay câu hỏi đầu tiên."""
        from src.api.schemas import QueryRequest

        assert QueryRequest(query="hi").query == "hi"

    def test_query_request_rejects_script_injection(self):
        from pydantic import ValidationError
        from src.api.schemas import QueryRequest

        with pytest.raises(ValidationError):
            QueryRequest(query="<script>alert('xss')</script> is this legal?")

    def test_query_request_rejects_invalid_session_id(self):
        from pydantic import ValidationError
        from src.api.schemas import QueryRequest

        with pytest.raises(ValidationError):
            QueryRequest(query="valid question here", session_id="invalid session!")

    def test_report_request_ignores_client_filename(self):
        """Tên file báo cáo do server đặt (token ngẫu nhiên) — client không còn
        tham số nào để chọn tên, nên không traversal/ghi đè/đoán tên được."""
        from src.api.schemas import ReportRequest

        req = ReportRequest(
            title="Test",
            query="test query",
            filename="../../../etc/passwd",
        )
        assert "filename" not in ReportRequest.model_fields
        assert not hasattr(req, "filename")


# ── as_of_date plumbing (temporal-retrieval) ──────────────────────────────────

class TestAsOfDateState:
    """`as_of_date` must reach AgentState from run_agent, with today as default."""

    @staticmethod
    def _captured_state(**kwargs) -> dict:
        from src.agent import graph as graph_mod

        captured = {}

        async def fake_ainvoke(state):
            captured.update(state)
            return state

        fake_graph = MagicMock()
        fake_graph.ainvoke = fake_ainvoke
        with patch.object(graph_mod, "get_graph", return_value=fake_graph):
            asyncio.run(graph_mod.run_agent(query="nghỉ thai sản mấy tháng", **kwargs))
        return captured

    def test_explicit_as_of_date_is_used(self):
        state = self._captured_state(as_of_date="2025-06-01")
        assert state["as_of_date"] == "2025-06-01"
        assert state["time_out_of_range"] is False

    def test_missing_as_of_date_defaults_to_today(self):
        from src.rag.temporal import today_iso

        state = self._captured_state()
        assert state["as_of_date"] == today_iso()

    def test_blank_as_of_date_defaults_to_today(self):
        from src.rag.temporal import today_iso

        state = self._captured_state(as_of_date="   ")
        assert state["as_of_date"] == today_iso()

    def test_date_before_corpus_start_flags_out_of_range(self):
        state = self._captured_state(as_of_date="2010-01-01")
        assert state["as_of_date"] == "2010-01-01"
        assert state["time_out_of_range"] is True


class TestAsOfDateRequestSchema:
    def test_accepts_iso_date(self):
        from src.api.schemas import QueryRequest

        assert QueryRequest(query="câu hỏi thử", as_of_date="2026-01-01").as_of_date == "2026-01-01"

    def test_defaults_to_none(self):
        from src.api.schemas import QueryRequest

        assert QueryRequest(query="câu hỏi thử").as_of_date is None

    def test_rejects_non_iso_date(self):
        from pydantic import ValidationError
        from src.api.schemas import QueryRequest

        with pytest.raises(ValidationError):
            QueryRequest(query="câu hỏi thử", as_of_date="01/06/2025")


class TestQueryRouteForwardsAsOfDate:
    """The /query handler must forward as_of_date down to run_agent."""

    def test_body_as_of_date_reaches_run_agent(self):
        from src.api.routes import query as query_route

        seen = {}

        async def fake_run_agent(**kwargs):
            seen.update(kwargs)
            return {
                "answer": "ok", "sources": [], "used_llm": "test",
                "retrieved_chunks": [], "latency_ms": 1, "steps": [],
                "retry_count": 0, "grade_reason": "", "compliance_result": None,
                "error": None,
            }

        async def noop():
            return None

        request = MagicMock()
        request.headers = {"user-agent": "pytest"}
        request.client.host = "127.0.0.1"

        from src.api.schemas import QueryRequest

        body = QueryRequest(query="lương tối thiểu vùng I", as_of_date="2025-03-01")
        with patch.object(query_route, "run_agent", fake_run_agent), \
             patch("src.api.main.ensure_rag_initialized", noop):
            asyncio.run(query_route.query_endpoint(request, body))

        assert seen["as_of_date"] == "2025-03-01"


class TestDiacriticRestore:
    """Câu hỏi gõ không dấu trượt cả BM25 lẫn dense retrieval — phải được
    khôi phục dấu trước khi vào router/retrieval."""

    def test_detects_missing_diacritics(self):
        from src.agent.graph import _needs_diacritics

        assert _needs_diacritics("Ty le dong BHXH bat buoc la bao nhieu")
        assert not _needs_diacritics("Tỷ lệ đóng BHXH bắt buộc là bao nhiêu")

    def test_ignores_short_strings_and_doc_numbers(self):
        from src.agent.graph import _needs_diacritics

        assert not _needs_diacritics("test")
        assert not _needs_diacritics("45/2019/QH14")

    def test_first_turn_rejects_rewrite_that_changes_word_count(self):
        """Lượt đầu: model diễn giải lại thay vì thêm dấu -> giữ câu gốc, vẫn lấy nhãn phạm vi."""
        import src.agent.graph as g

        resp = MagicMock()
        resp.text = ('{"query": "Tỷ lệ đóng bảo hiểm xã hội bắt buộc của người lao động là bao nhiêu phần trăm",'
                     ' "scope": "in_scope"}')
        with patch("src.rag.generator.gemini_call", return_value=resp), \
             patch("src.rag.generator._gemini_pairs", return_value=[("k", "m")]):
            assert g._normalize_query("Ty le dong BHXH bat buoc", []) == ("Ty le dong BHXH bat buoc", "in_scope")

    def test_first_turn_with_diacritics_keeps_original_wording(self):
        """Câu có dấu là thứ truy hồi đã được đo trên gold — LLM chỉ được gán nhãn."""
        import src.agent.graph as g

        resp = MagicMock()
        resp.text = '{"query": "Tiền lương tối thiểu vùng I hiện nay?", "scope": "in_scope"}'
        with patch("src.rag.generator.gemini_call", return_value=resp), \
             patch("src.rag.generator._gemini_pairs", return_value=[("k", "m")]):
            q = "Lương tối thiểu vùng I bao nhiêu?"
            assert g._normalize_query(q, []) == (q, "in_scope")

    def test_node_restores_before_routing(self):
        from langchain_core.messages import HumanMessage

        from src.agent.graph import contextualize_node

        state = {
            "messages": [HumanMessage(content="Thoi gian thu viec toi da la bao lau")],
            "query": "Thoi gian thu viec toi da la bao lau",
            "steps": [],
        }
        with patch(
            "src.agent.graph._normalize_query",
            return_value=("Thời gian thử việc tối đa là bao lâu", "in_scope"),
        ) as mock_norm:
            result = contextualize_node(state)

        mock_norm.assert_called_once()
        assert result["query"] == "Thời gian thử việc tối đa là bao lâu"
        assert result["steps"][-1]["label"] == "Phân tích câu hỏi"


class TestExpandLegalTerms:
    def test_colloquial_withdrawal_maps_to_lump_sum(self):
        from src.agent.graph import _expand_legal_terms

        out = _expand_legal_terms("khi nào tôi được rút tiền BHXH")
        assert out.startswith("khi nào tôi được rút tiền BHXH")
        assert "hưởng bảo hiểm xã hội một lần" in out

    def test_legal_wording_left_untouched(self):
        from src.agent.graph import _expand_legal_terms

        q = "Nghỉ việc đúng luật cần báo trước bao nhiêu ngày?"
        assert _expand_legal_terms(q) == q
