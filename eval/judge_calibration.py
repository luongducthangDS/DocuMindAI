"""eval/judge_calibration.py — LLM-judge (faithfulness) có đồng thuận với người không?

Không gọi LLM. Hai lệnh:

  python eval/judge_calibration.py sample   # sinh data/eval/judge_labels_todo.csv (50 câu, seed cố định)
  python eval/judge_calibration.py kappa data/eval/judge_labels_todo.csv   # sau khi người điền human_label

CSV gửi cho người KHÔNG chứa điểm judge (để chấm mù); điểm judge được nối lại theo `id` từ
báo cáo eval (reports/eval_e2e.json, nhánh pre_filter, trường `faithfulness`), hoặc đọc từ cột
`judge_score` nếu CSV có cột này. judge_pass = faithfulness >= --threshold (mặc định 1.0: mọi
khẳng định đều có căn cứ). human_label: 1 = mọi khẳng định trong câu trả lời đúng luật/có căn cứ
(đối chiếu ground_truth), 0 = có khẳng định sai hoặc bịa. Ô trống = chưa chấm, bị bỏ qua.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data/eval/legal_qa_200.json"
REPORT = ROOT / "reports/eval_e2e.json"
TODO = ROOT / "data/eval/judge_labels_todo.csv"
SEED = 20261216
COLS = ["id", "temporal_kind", "question", "ground_truth", "system_answer", "answer_source", "human_label"]


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    """κ = (po - pe)/(1 - pe). None khi pe = 1 (cả hai luôn cho cùng một nhãn: κ không xác định)."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("hai danh sách nhãn phải cùng độ dài và không rỗng")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(human: list[int], judge: list[int]) -> dict:
    n = len(human)
    return {"n": n, "percent_agreement": sum(x == y for x, y in zip(human, judge)) / n,
            "kappa": cohen_kappa(human, judge),
            "human_pass_rate": sum(human) / n, "judge_pass_rate": sum(judge) / n}


def _bucket(f) -> str:
    return "none" if f is None else "full" if f >= 1.0 else "low"


def sample(gold: list[dict], report_rows: list[dict], n: int = 50, seed: int = SEED, arm: str = "pre_filter",
           low_cap: int = 15, none_cap: int = 5) -> list[dict]:
    """Phân tầng theo nhóm điểm judge (low <1 / none = judge không chấm / full =1) rồi xoay vòng
    theo temporal_kind trong mỗi nhóm. Cố ý lấy dư nhóm `low` (hiếm) — nên κ trên mẫu này KHÔNG
    phải κ trên phân phối thật. Cố định theo (seed, thứ tự id)."""
    rep = {r["id"]: r["arms"][arm] for r in report_rows if arm in r.get("arms", {})}
    by_bucket: dict = defaultdict(lambda: defaultdict(list))
    for g in sorted(gold, key=lambda g: g["id"]):
        if g["id"] in rep and rep[g["id"]].get("answer"):
            by_bucket[_bucket(rep[g["id"]].get("faithfulness"))][g["temporal_kind"]].append(g)
    rng = random.Random(seed)
    size = {b: sum(map(len, by_bucket[b].values())) for b in ("low", "none", "full")}
    quota = {"low": min(size["low"], low_cap), "none": min(size["none"], none_cap)}
    quota["full"] = min(size["full"], n - quota["low"] - quota["none"])
    picked = []
    for b in ("low", "none", "full"):
        groups = [rng.sample(v, len(v)) for _, v in sorted(by_bucket[b].items())]
        order = list(range(len(groups)))
        rng.shuffle(order)
        got = []
        while len(got) < quota[b] and any(groups):
            for i in order:
                if groups[i] and len(got) < quota[b]:
                    got.append(groups[i].pop())
        picked += got
    rng.shuffle(picked)
    return picked


def write_todo(picked: list[dict], report_rows: list[dict], path: Path, source: str, arm: str = "pre_filter") -> None:
    rep = {r["id"]: r["arms"][arm] for r in report_rows}
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel đọc đúng tiếng Việt
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for g in picked:
            w.writerow({"id": g["id"], "temporal_kind": g["temporal_kind"], "question": g["question"],
                        "ground_truth": g.get("ground_truth", ""), "system_answer": rep[g["id"]]["answer"],
                        "answer_source": source, "human_label": ""})


def load_pairs(csv_path: Path, report_rows: list[dict] | None, arm: str, threshold: float) -> tuple[list[int], list[int], dict]:
    rep = {r["id"]: r["arms"][arm].get("faithfulness") for r in (report_rows or []) if arm in r.get("arms", {})}
    human, judge, skipped = [], [], {"unlabelled": 0, "judge_none": 0}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lab = (row.get("human_label") or "").strip()
            if not lab:
                skipped["unlabelled"] += 1
                continue
            if lab not in ("0", "1"):
                raise ValueError(f"human_label của {row['id']} phải là 0 hoặc 1, gặp {lab!r}")
            raw = row.get("judge_score")
            score = float(raw) if raw not in (None, "") else rep.get(row["id"])
            if score is None:
                skipped["judge_none"] += 1
                continue
            human.append(int(lab))
            judge.append(int(score >= threshold))
    return human, judge, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--out", type=Path, default=TODO)
    k = sub.add_parser("kappa")
    k.add_argument("csv", type=Path)
    k.add_argument("--threshold", type=float, default=1.0)
    for p in (s, k):
        p.add_argument("--report", type=Path, default=REPORT)
        p.add_argument("--arm", default="pre_filter")
    a = ap.parse_args()

    rep = json.loads(a.report.read_text(encoding="utf-8"))
    if a.cmd == "sample":
        gold = json.loads(GOLD.read_text(encoding="utf-8"))
        picked = sample(gold, rep["rows"], a.n, arm=a.arm)
        src = f"{a.report.name}@{rep['meta'].get('git_sha', '?')} arm={a.arm}"
        write_todo(picked, rep["rows"], a.out, src, a.arm)
        print(f"đã ghi {len(picked)} câu → {a.out} (human_label để trống)")
        return
    human, judge, skipped = load_pairs(a.csv, rep["rows"], a.arm, a.threshold)
    if not human:
        sys.exit(f"Chưa có nhãn người nào (bỏ qua: {skipped}). Điền cột human_label (0/1) rồi chạy lại.")
    print(json.dumps({**agreement(human, judge), "threshold": a.threshold, "skipped": skipped}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
