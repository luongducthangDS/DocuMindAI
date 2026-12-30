"""Harness của một lượt hỏi: ngân sách, và truy hồi chạy song song với bước phân tích."""
import threading
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from src.agent import budget
from src.agent import graph as G


def test_budget_skips_optional_steps_and_clamps_timeouts():
    assert budget.allows("research") and budget.charge(45) == 45  # ngoài một lượt: không giới hạn
    token = budget.start(deadline_s=30, max_llm_calls=3)
    try:
        assert budget.allows("research")
        assert budget.charge(45) <= 30  # timeout co theo thời gian còn lại
        budget.charge(45)
        assert not budget.allows("grade")  # còn đúng một lời gọi, để dành cho câu trả lời
        assert budget.current().skipped == ["grade"]
    finally:
        budget.reset(token)


def test_first_turn_retrieves_while_the_question_is_being_analysed():
    retrieving = threading.Event()

    def fake_retrieve(_state):
        retrieving.set()
        return {"retrieved_chunks": ["c1"], "steps": [{"label": "Tìm kiếm tài liệu", "detail": "", "ms": 1}]}

    def fake_normalize(q, _history):
        assert retrieving.wait(5), "truy hồi phải chạy song song, không đợi bước phân tích xong"
        return q, "in_scope"

    q = "Thời gian thử việc tối đa là bao lâu?"
    state = {"messages": [HumanMessage(content=q)], "query": q, "steps": []}
    with patch.object(G, "retrieve_node", fake_retrieve), patch.object(G, "_normalize_query", fake_normalize):
        out = G.contextualize_node(state)
    assert out["prefetched"]["retrieved_chunks"] == ["c1"]
    # do_retrieve nhận lại kết quả, không truy hồi lần nữa.
    again = G.retrieve_node({**state, **out})
    assert again["retrieved_chunks"] == ["c1"]
    assert [s["label"] for s in again["steps"]] == ["Phân tích câu hỏi", "Tìm kiếm tài liệu"]
