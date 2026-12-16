"""
eval/ci_gate.py — fail a PR whose retrieval quality regresses against the committed baseline.

Compares one arm of a fresh temporal_eval report with reports/eval_baseline.json and
prints a Markdown table (appended to $GITHUB_STEP_SUMMARY in CI).

  python eval/ci_gate.py reports/ci_eval.json --baseline reports/eval_baseline.json

Updating the baseline is a deliberate act — copy the new report over it in the PR that
earns the improvement, so the diff shows the number moving.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# metric → max allowed drop (absolute). Retrieval over a live index with an API embedder
# is near- but not bit-deterministic, so an exact-equality gate would flake.
GATED = {"recall_at_1": 0.03, "recall_at_5": 0.02, "recall_at_8": 0.02, "mrr": 0.03, "context_clean": 0.02}
SHOWN = [*GATED, "retrieve_ms_p50", "retrieve_ms_p95"]


# Cổng định tuyến intent (eval/route_eval.py): cùng cơ chế, metric khác.
ROUTE_GATED = {"accuracy": 0.02}


def gate(new: dict, base: dict, gated: dict | None = None, shown: list | None = None) -> tuple[list[str], str]:
    gated = GATED if gated is None else gated
    failures, lines = [], ["| metric | baseline | PR | Δ |", "|---|---:|---:|---:|"]
    for m in (SHOWN if shown is None else shown):
        b, n = base.get(m), new.get(m)
        if b is None or n is None:
            continue
        ms = m.endswith("_ms_p50") or m.endswith("_ms_p95")
        fmt = (lambda x: f"{x:.0f} ms") if ms else (lambda x: f"{x:.3f}")
        mark = ""
        if m in gated and n < b - gated[m]:
            failures.append(f"{m}: {b:.3f} → {n:.3f} (cho phép giảm tối đa {gated[m]})")
            mark = " ❌"
        lines.append(f"| {m} | {fmt(b)} | {fmt(n)} | {n - b:+.3f}{mark} |" if not ms
                     else f"| {m} | {fmt(b)} | {fmt(n)} | {n - b:+.0f} ms |")
    return failures, "\n".join(lines)


def paired(new_rows: list, base_rows: list, arm: str = "pre_filter") -> str:
    """Câu thắng/thua so với baseline (cùng câu, cùng nhãn). Với n≈170 và kết quả đã cố định,
    số câu đổi chiều nói nhiều hơn chênh lệch tỷ lệ (CI95 của recall@1 ≈ ±0.05)."""
    base = {r["id"]: r["arms"][arm]["context"].get("gold_rank") for r in base_rows}
    lines = ["| | thắng | thua |", "|---|---:|---:|"]
    for label, k, single_only in (("hạng 1 (câu một điều)", 1, True), ("top-8", 8, False)):
        win = loss = 0
        for r in new_rows:
            if r["id"] not in base or not r.get("has_gold") or (single_only and r.get("multi_clause")):
                continue
            was, now = (base[r["id"]] or 99) <= k, (r["arms"][arm]["context"].get("gold_rank") or 99) <= k
            win += now and not was
            loss += was and not now
        lines.append(f"| {label} | {win} | {loss} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--baseline", type=Path, default=Path("reports/eval_baseline.json"))
    p.add_argument("--arm", default="pre_filter")
    p.add_argument("--route", action="store_true", help="report là reports/route_eval.json (mặc định baseline: reports/route_baseline.json)")
    args = p.parse_args()

    if args.route:
        base_path = Path("reports/route_baseline.json") if args.baseline == Path("reports/eval_baseline.json") else args.baseline
        new = json.loads(args.report.read_text(encoding="utf-8"))
        base = json.loads(base_path.read_text(encoding="utf-8"))
        failures, table = gate(new["summary"], base["summary"], ROUTE_GATED, ["accuracy", "accuracy_fast_path", "fast_path_coverage"])
        md = f"### Route eval — {new['meta']['n_scored']} câu\n\n{table}\n\n" + (
            "**FAIL**\n- " + "\n- ".join(failures) if failures else "**PASS**") + "\n"
        print(md)
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as f:
                f.write(md)
        sys.exit(1 if failures else 0)

    new = json.loads(args.report.read_text(encoding="utf-8"))
    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    if new["meta"]["gold_set"] != base["meta"]["gold_set"] or new["meta"]["n_questions"] != base["meta"]["n_questions"]:
        sys.exit("Gold set khác baseline — cập nhật reports/eval_baseline.json cùng PR đổi gold set.")
    failures, table = gate(new["summary"]["overall"][args.arm], base["summary"]["overall"][args.arm])
    # Câu chạy thiếu nhánh dense (embedding 429) là số đo BM25, rerank lỗi là thứ tự RRF — PASS trên đó là PASS giả.
    if degraded := new["meta"].get("n_degraded"):
        failures.append(f"{degraded} câu đo thiếu bước (embedding/rerank lỗi hoặc quota) — chạy lại, đừng so")

    md = f"### Retrieval eval — arm `{args.arm}`, {new['meta']['n_questions']} câu\n\n{table}\n"
    if base.get("rows") and new.get("rows"):
        md += f"\nSo theo từng câu với baseline:\n\n{paired(new['rows'], base['rows'], args.arm)}\n"
    md += "\n" + ("**FAIL**\n- " + "\n- ".join(failures) if failures else "**PASS** — không metric nào tụt quá ngưỡng.") + "\n"
    print(md)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
