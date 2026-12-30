"""Ngân sách của MỘT lượt hỏi: thời gian và số lời gọi LLM.

Harness (src/agent/harness.py) mở ngân sách; `generator.gemini_call` — điểm duy nhất mọi lời
gọi LLM đi qua — trừ vào đó và co timeout theo thời gian còn lại; các bước PHỤ (research,
chấm/viết lại, phân tích điều kiện) hỏi `allows()` trước khi chạy. Ngoài một lượt (ingest,
eval gọi thẳng generator) không có ngân sách: mọi thứ chạy như cũ.

Module riêng, không import gì của dự án: generator, graph, research đều dùng được mà không vòng.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import ContextVar, copy_context

# Còn ít hơn mức này thì không bắt đầu thêm bước phụ: phần còn lại dành cho câu trả lời.
_ANSWER_RESERVE_S = 8.0
# Timeout tối thiểu cho một lời gọi: hết giờ rồi vẫn cho câu trả lời cơ hội ra.
_MIN_CALL_TIMEOUT_S = 10.0


class TurnBudget:
    def __init__(self, deadline_s: float, max_llm_calls: int) -> None:
        self.deadline = time.monotonic() + deadline_s
        self.max_llm_calls = max_llm_calls
        self.llm_calls = 0
        self.skipped: list[str] = []

    def remaining(self) -> float:
        return self.deadline - time.monotonic()


_current: ContextVar[TurnBudget | None] = ContextVar("documind_turn_budget", default=None)


def start(deadline_s: float, max_llm_calls: int):
    """Trả token — `reset` trong finally."""
    return _current.set(TurnBudget(deadline_s, max_llm_calls))


def reset(token) -> None:
    _current.reset(token)


def current() -> TurnBudget | None:
    return _current.get()


def allows(step: str) -> bool:
    """Bước phụ `step` còn được chạy không. Từ chối thì ghi lại tên bước."""
    b = _current.get()
    if b is None:
        return True
    # Chừa một lời gọi cho câu trả lời.
    if b.remaining() > _ANSWER_RESERVE_S and b.llm_calls < b.max_llm_calls - 1:
        return True
    if step not in b.skipped:
        b.skipped.append(step)
    return False


def bounded(seconds: float, default, fn, *args):
    """Chạy một bước PHỤ, chờ tối đa `seconds` rồi đi tiếp với `default`. Ngoài một lượt hỏi
    (eval, ingest) thì chờ bao lâu cũng được. Thread bị bỏ lại tự chạy nốt."""
    if _current.get() is None:
        return fn(*args)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(copy_context().run, fn, *args)
    try:
        return future.result(timeout=seconds)
    except FutureTimeout:
        return default
    finally:
        pool.shutdown(wait=False)


def charge(timeout: float) -> float:
    """Gọi ngay trước mỗi lời gọi LLM: đếm, và trả timeout đã co theo thời gian còn lại."""
    b = _current.get()
    if b is None:
        return timeout
    b.llm_calls += 1
    return min(timeout, max(b.remaining(), _MIN_CALL_TIMEOUT_S))
