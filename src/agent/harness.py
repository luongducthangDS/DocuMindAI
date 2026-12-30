"""Harness: lõi điều phối DUY NHẤT của một lượt hỏi — REST và WebSocket cùng đi qua đây.

`run_turn` chạy đồ thị LangGraph (src/agent/graph.py) trong một lượt có ngân sách và phát sự kiện:
    ("step", {label, detail, ms})   mỗi bước vừa xong
    ("token", str)                  chữ của câu trả lời (chỉ khi stream=True)
    ("done", AgentState)            trạng thái cuối: answer, sources, intent, degraded, budget
Đường gọi (route) chỉ lo giao thức, phiên hội thoại và trace.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage
from loguru import logger

from src.agent import budget
from src.agent import graph as G
from src.config import get_settings
from src.rag import generator
from src.rag.context import (
    PUBLIC_CONTEXT, degraded_flags, reset_current_context, reset_degraded,
    set_current_context, start_degraded,
)
from src.rag.temporal import is_out_of_range, today_iso


def initial_state(query: str, session_id: str, history: list[dict] | None,
                  as_of_date: str | None, retrieval_ctx, defer_answer: bool) -> G.AgentState:
    # Thiếu as_of_date = tra theo quy định hiện hành hôm nay.
    as_of = (as_of_date or "").strip() or today_iso()
    messages = [HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
                for m in (history or [])[-6:]] + [HumanMessage(content=query)]  # 3 lượt gần nhất
    return {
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
        "time_out_of_range": is_out_of_range(as_of, G.corpus_earliest_point_in_time()),
        # as_of luôn lấy từ tham số, không từ context của caller: ngày lọc và ngày generator trích
        # dẫn không bao giờ lệch nhau.
        "retrieval_ctx": replace(retrieval_ctx or PUBLIC_CONTEXT, as_of_date=as_of),
        "defer_answer": defer_answer,
        "prefetched": None,
    }


async def _stream(state: G.AgentState) -> AsyncIterator[str]:
    mode = G._answer_mode(state)
    async for token in generator.stream_answer(
        state["query"], state.get("retrieved_chunks") or [], as_of_date=state["as_of_date"],
        # Khối bảng/phép tính dựng từ câu GỐC: truy vấn đã viết lại mất dữ kiện.
        block_query=state.get("original_query") or state["query"],
        **({"answer_mode": mode} if mode else {}),
    ):
        yield token


async def run_turn(
    query: str,
    session_id: str = "default",
    history: list[dict] | None = None,
    as_of_date: str | None = None,
    retrieval_ctx=None,
    stream: bool = False,
) -> AsyncIterator[tuple[str, object]]:
    s = get_settings()
    state = initial_state(query, session_id, history, as_of_date, retrieval_ctx, defer_answer=stream)
    t0 = time.monotonic()
    budget_token = budget.start(s.turn_deadline_s, s.turn_max_llm_calls)
    # Cả tool do LLM gọi cũng lọc theo đúng context này.
    ctx_token = set_current_context(state["retrieval_ctx"])
    degraded_token = start_degraded()
    verified_token = generator.start_verified_sources()
    try:
        if stream:
            sent = 0
            async for state in G.get_graph().astream(state, stream_mode="values"):
                for step in (state.get("steps") or [])[sent:]:
                    # Chấm ra "liên quan" là chuyện nội bộ; chỉ báo khi nó khiến hệ thống tìm lại.
                    if not (step["label"] == "Đánh giá độ liên quan" and state.get("grade") == "relevant"):
                        yield "step", step
                sent = len(state.get("steps") or [])
        else:
            state = await G.get_graph().ainvoke(state)

        # Đồ thị dừng trước khi sinh câu trả lời (stream=True): sinh ở đây, phát từng chữ.
        if stream and not state.get("answer"):
            parts: list[str] = []
            async for token in _stream(state):
                parts.append(token)
                yield "token", token
            answer = "".join(parts)
            chunks = state.get("retrieved_chunks") or []
            state = {
                **state,
                "answer": answer,
                "sources": generator._merge_verified(
                    generator._cited_sources(answer, chunks), generator.recorded_verified_sources()),
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }
            G.persist_node(state)

        b = budget.current()
        state = {**state, "degraded": degraded_flags(),
                 "budget": {"llm_calls": b.llm_calls, "skipped": list(b.skipped),
                            "seconds": round(time.monotonic() - t0, 1)}}
        logger.info("turn session={} llm_calls={} seconds={} skipped={} steps={}",
                    session_id, b.llm_calls, state["budget"]["seconds"], b.skipped,
                    [(st["label"], st["ms"]) for st in state.get("steps") or []])
        if state["degraded"]:
            logger.warning("DEGRADED answer session={} flags={}", session_id, state["degraded"])
        yield "done", state
    finally:
        generator.reset_verified_sources(verified_token)
        reset_degraded(degraded_token)
        reset_current_context(ctx_token)
        budget.reset(budget_token)
