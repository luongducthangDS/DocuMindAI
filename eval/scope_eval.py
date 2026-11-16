"""Đo cổng phạm vi: LLM (graph._normalize_query) so với regex — và cổng cosine dự phòng.

    python eval/scope_eval.py --pace 2 --output reports/scope_eval.json
    python eval/scope_eval.py --no-gold --cosine          # thêm: cosine bắt được bao nhiêu câu ngoài phạm vi

Bộ câu: data/eval/scope_questions.json (55 câu: ngoài phạm vi / lẫn ý / không dấu / giao tiếp)
+ legal_qa_200 (199 câu trong phạm vi, 9 câu category=out_of_scope).

Hai lỗi cần đo, đọc theo từng câu (rows), không chỉ theo tỷ lệ:
- leak: câu phải từ chối mà cổng cho đi tra cứu.
- false_refusal: câu phải tra cứu mà cổng chặn (out_of_scope hoặc nhãn giao tiếp) — tệ hơn leak,
  vì cổng sau (cosine, prompt trả lời) không cứu lại được.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.agent import graph  # noqa: E402
from src.config import get_settings  # noqa: E402

SCOPE_SET = _REPO_ROOT / "data" / "eval" / "scope_questions.json"
GOLD = _REPO_ROOT / "data" / "eval" / "legal_qa_200.json"

# Mốc so sánh: regex ngoài phạm vi + mẫu giao tiếp mở có trong working tree trước 2026-11-13 (chưa
# từng commit, chưa từng được gọi). Giữ ở đây — không ở src — chỉ để có con số trả lời câu hỏi
# "regex có đủ không".
_REGEX_OOS = re.compile(
    r"(vấn\s*đề\s*tình\s*cảm|chuyện\s*(tình\s*cảm|tình\s*yêu|yêu\s*đương)|"
    r"bạn\s*(trai|gái)|người\s*yêu|chia\s*tay|tình\s*yêu|hẹn\s*hò|"
    r"buồn\s*(chán|bã|lòng)|tâm\s*lý\s*(trị\s*liệu|tư\s*vấn)|trầm\s*cảm|"
    r"lo\s*lắng\s*(cá\s*nhân|cuộc\s*sống)|mệt\s*mỏi\s*(tinh\s*thần|tâm\s*hồn)|"
    r"nấu\s*ăn|món\s*ăn|công\s*thức\s*(nấu|làm)|du\s*lịch\s*(ở\s*đâu|nơi\s*nào)|"
    r"giải\s*trí|phim\s*ảnh|âm\s*nhạc|thể\s*thao\s*(bóng\s*đá|cầu\s*lông)|"
    r"trò\s*chơi\s*(game|điện\s*tử)|mua\s*sắm\s*(ở\s*đâu|chỗ\s*nào))",
    re.IGNORECASE,
)
_REGEX_CONV_OPEN = re.compile(
    r"(chưa\s*(hỏi|muốn\s*hỏi|bàn|tra\s*cứu).*công\s*việc|muốn\s*nói\s*chuyện\s*(trước|đã|chút)|"
    r"nói\s*chuyện\s*(trước|đã|chút|đi)|tâm\s*sự|chuyện\s*trò|làm\s*quen|"
    r"bạn\s*(là\s*ai|tên\s*là\s*gì|tên\s*gì)|bạn\s*(làm|giúp|tra\s*cứu|biết)\s*được\s*gì|"
    r"hướng\s*dẫn\s*(sử\s*dụng|cách\s*dùng)|bạn\s*khỏe\s*không|hôm\s*nay\s*(thế\s*nào|bạn\s*thế\s*nào))",
    re.IGNORECASE,
)


def regex_bucket(q: str) -> str:
    if _REGEX_CONV_OPEN.search(q) or graph.get_conversational_response(q):
        return "conversational"
    if _REGEX_OOS.search(q):
        return "out_of_scope"
    return "in_scope"


def bucket(scope: str | None) -> str:
    if scope in ("in_scope", "out_of_scope"):
        return scope
    return "llm_failed" if scope is None else "conversational"


def load_questions(with_gold: bool) -> list[dict]:
    rows = [{**q, "set": "scope"} for q in json.loads(SCOPE_SET.read_text(encoding="utf-8"))["questions"]]
    if with_gold:
        for q in json.loads(GOLD.read_text(encoding="utf-8")):
            oos = q.get("temporal_kind") == "out_of_scope"
            rows.append({"id": q["id"], "question": q["question"], "set": "gold",
                         "expect": "out_of_scope" if oos else "in_scope", "kind": "gold"})
    return rows


def summarize(rows: list[dict], key: str) -> dict:
    """Tỷ lệ theo nhóm expect. `key`: cột dự đoán ('llm' | 'regex')."""
    out: dict = {}
    for expect in ("in_scope", "out_of_scope", "conversational"):
        group = [r for r in rows if r["expect"] == expect]
        if not group:
            continue
        ok = sum(r[key] == expect for r in group)
        entry = {"n": len(group), "correct": ok, "accuracy": round(ok / len(group), 3)}
        if expect == "in_scope":
            entry["false_refusal"] = sum(r[key] in ("out_of_scope", "conversational") for r in group)
        if expect == "out_of_scope":
            entry["leak"] = sum(r[key] in ("in_scope", "llm_failed") for r in group)
        entry["llm_failed"] = sum(r[key] == "llm_failed" for r in group)
        out[expect] = entry
    return out


def add_cosine(rows: list[dict]) -> None:
    """Câu phải từ chối: nếu LLM sập, cổng cosine của generator có chặn được không?"""
    from eval.temporal_eval import _build_retriever
    from src.rag.context import RetrievalContext
    from src.rag.grader import cosine_verdict
    from src.rag.retriever import retrieve_with_context

    _build_retriever()
    for r in rows:
        if r["expect"] != "out_of_scope":
            continue
        verdict, best = cosine_verdict(retrieve_with_context(graph._expand_legal_terms(r["question"]),
                                                             RetrievalContext()))
        r["cosine_verdict"], r["cosine"] = verdict, None if best is None else round(best, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="reports/scope_eval.json")
    ap.add_argument("--pace", type=float, default=0.0, help="giây nghỉ giữa hai câu (hạn mức RPM)")
    ap.add_argument("--no-gold", action="store_true", help="chỉ bộ scope_questions, bỏ 208 câu gold")
    ap.add_argument("--cosine", action="store_true", help="đo thêm cổng cosine trên câu ngoài phạm vi (cần index)")
    args = ap.parse_args()

    rows = load_questions(not args.no_gold)
    for i, r in enumerate(rows, 1):
        t0 = time.perf_counter()
        normalized, scope = graph._normalize_query(r["question"], [])
        r.update(scope=scope, llm=bucket(scope), regex=regex_bucket(r["question"]),
                 normalized=normalized if normalized != r["question"] else None,
                 latency_s=round(time.perf_counter() - t0, 2))
        flag = "" if r["llm"] == r["expect"] else "  <-- " + r["llm"]
        print(f"[{i}/{len(rows)}] {r['id']:<9} {r['expect']:<14} {r['scope']!s:<13} {r['latency_s']:>5}s{flag}")
        if args.pace and i < len(rows):
            time.sleep(args.pace)
    if args.cosine:
        add_cosine(rows)

    s = get_settings()
    lat = [r["latency_s"] for r in rows if r["scope"] is not None]
    report = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "git_sha": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                      text=True, cwd=_REPO_ROOT).stdout.strip(),
            "models": s.gemini_judge_models or "(default pairs)",
            "fpt_models": s.fpt_models or "",
            "n": len(rows),
        },
        "summary": {
            "llm": summarize(rows, "llm"),
            "regex": summarize(rows, "regex"),
            "llm_latency_p50_s": round(statistics.median(lat), 2) if lat else None,
            "llm_latency_p95_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2) if lat else None,
        },
        "rows": rows,
    }
    if args.cosine:
        oos = [r for r in rows if r["expect"] == "out_of_scope"]
        report["summary"]["cosine_on_out_of_scope"] = {
            v: sum(r.get("cosine_verdict") == v for r in oos) for v in ("hopeless", "weak", "confident", None)
        }
    out = _REPO_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
