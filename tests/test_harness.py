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


async def test_stream_moves_on_when_a_model_sends_no_first_token(monkeypatch):
    import time

    from src.rag import generator

    def fake_thread(model_name, _api_key, _prompt, q):
        if model_name == "cham":
            time.sleep(1.0)
        q.put(("token", model_name))
        q.put(("end", None))

    monkeypatch.setattr(generator, "_STREAM_FIRST_TOKEN_TIMEOUT_S", 0.2)
    monkeypatch.setattr(generator, "_stream_chunks_in_thread", fake_thread)
    monkeypatch.setattr(generator, "_gemini_pairs", lambda _m: [("k1", "cham"), ("k1", "nhanh")])
    monkeypatch.setattr(generator, "_analysis_block", lambda *_a: "")
    monkeypatch.setattr(generator, "_PAIR_DOWN_UNTIL", {})
    from tests.test_rest_ws_parity import _chunk

    chunks = [_chunk("45/2019/QH14", "Điều 25", "2021-01-01")]
    tokens = [t async for t in generator._stream_answer_raw("Thử việc bao lâu?", chunks)]
    assert tokens == ["nhanh"]


def test_optional_step_is_abandoned_when_the_model_is_slow():
    import time

    slow = lambda: time.sleep(1.0) or "trễ"
    assert budget.bounded(0.1, "bỏ qua", slow) == "trễ"  # ngoài một lượt hỏi: chờ đủ
    token = budget.start(30, 6)
    try:
        assert budget.bounded(0.1, "bỏ qua", slow) == "bỏ qua"
        assert budget.bounded(5, "bỏ qua", lambda: "kịp") == "kịp"
    finally:
        budget.reset(token)
