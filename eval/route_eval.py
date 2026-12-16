"""eval/route_eval.py — đo định tuyến intent OFFLINE (không LLM, không khoá API).

Chạy đúng code router đang dùng: smalltalk regex (`get_conversational_response`) rồi
`graph.fast_route` (cue + từ khoá + đường tắt). Câu mà `fast_route` trả đường tắt rỗng là câu
production sẽ hỏi router LLM; offline chỉ có intent dự phòng (`no_api_key`) nên tính riêng:
  accuracy            — mọi câu có nhãn offline, dự đoán = đường tắt hoặc dự phòng
  accuracy_fast_path  — chỉ câu đã được đường tắt quyết (số này không đổi khi có LLM)
  fast_path_coverage  — tỉ lệ câu được đường tắt quyết
Câu `offline: false` (out_of_scope, cần cổng phạm vi LLM) bị loại.

  python eval/route_eval.py            # ghi reports/route_eval.json
  python eval/route_eval.py --update-baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # chạy `python eval/route_eval.py` từ bất kỳ đâu
LABELS = ROOT / "data/eval/route_labels.json"
REPORT = ROOT / "reports/route_eval.json"
BASELINE = ROOT / "reports/route_baseline.json"


def predict(query: str) -> tuple[str, str]:
    """(intent, route) như router_node khi không có khoá API và scope=None."""
    from src.agent.graph import fast_route, get_conversational_response

    if get_conversational_response(query):
        return "smalltalk", "smalltalk"
    intent, path = fast_route(query)
    return intent, path or "llm_needed"


def score(rows: list[dict]) -> dict:
    """rows: [{id, question, label, pred, route}] → summary + confusion + per-label + errors."""
    labels = sorted({r["label"] for r in rows} | {r["pred"] for r in rows})
    conf: dict = defaultdict(Counter)
    for r in rows:
        conf[r["label"]][r["pred"]] += 1
    per = {}
    for l in labels:
        tp = conf[l][l]
        fp = sum(conf[o][l] for o in labels if o != l)
        fn = sum(conf[l][o] for o in labels if o != l)
        p, rc = (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None)
        per[l] = {"support": tp + fn, "precision": p, "recall": rc,
                  "f1": (2 * p * rc / (p + rc)) if p and rc else (0.0 if p is not None or rc is not None else None)}
    fast = [r for r in rows if r["route"] != "llm_needed"]
    ok = lambda rs: sum(r["pred"] == r["label"] for r in rs) / len(rs) if rs else None  # noqa: E731
    return {
        "summary": {"accuracy": ok(rows), "accuracy_fast_path": ok(fast),
                    "fast_path_coverage": len(fast) / len(rows) if rows else None},
        "per_label": per,
        "confusion": {l: dict(conf[l]) for l in labels if l in conf},
        "errors": [{k: r[k] for k in ("id", "question", "label", "pred", "route")} for r in rows if r["pred"] != r["label"]],
    }


def run(labels_path: Path = LABELS) -> dict:
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    items = data["labels"]
    rows = []
    for it in items:
        if not it.get("offline", True):
            continue
        pred, route = predict(it["question"])
        rows.append({"id": it["id"], "question": it["question"], "label": it["label"], "pred": pred, "route": route})
    out = score(rows)
    out["meta"] = {"labels_file": str(labels_path.relative_to(ROOT)) if labels_path.is_relative_to(ROOT) else str(labels_path),
                   "n_labelled": len(items), "n_scored": len(rows), "n_skipped_needs_llm": len(items) - len(rows),
                   "labels_reviewed": bool(data.get("_meta", {}).get("reviewed")),
                   "mode": "offline: smalltalk regex + graph.fast_route, không LLM"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true", help="chép kết quả sang reports/route_baseline.json (làm có chủ ý, cùng PR cải thiện)")
    args = ap.parse_args()
    res = run()
    REPORT.parent.mkdir(exist_ok=True)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    REPORT.write_text(text, encoding="utf-8")
    if args.update_baseline:
        BASELINE.write_text(text, encoding="utf-8")
    s = res["summary"]
    print(f"n={res['meta']['n_scored']} accuracy={s['accuracy']:.3f} fast_path={s['accuracy_fast_path']:.3f} "
          f"coverage={s['fast_path_coverage']:.3f} errors={len(res['errors'])}")


if __name__ == "__main__":
    main()
