"""Demo: cổng route bắt được regression. Phá luật cue TRONG BỘ NHỚ (monkeypatch, không đụng file nguồn),
chạy route_eval + cổng ci_gate --route, in baseline vs bản hỏng, thoát 0 chỉ khi cổng fail với bản hỏng.

  python scripts/demo_regression.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import ci_gate, route_eval  # noqa: E402

SHOWN = ["accuracy", "accuracy_fast_path", "fast_path_coverage"]


def broken_run() -> dict:
    """route_eval.run() khi `cue_intent` luôn rỗng (mất toàn bộ cue false_premise/table_lookup/...)."""
    import src.agent.graph as g

    orig = g.cue_intent
    g.cue_intent = lambda q: ""  # chỉ bản trong bộ nhớ; hoàn lại ngay sau khi đo
    try:
        return route_eval.run()
    finally:
        g.cue_intent = orig


def compare() -> tuple[dict, dict, list[str], str]:
    base = json.loads(route_eval.BASELINE.read_text(encoding="utf-8"))
    bad = broken_run()
    failures, table = ci_gate.gate(bad["summary"], base["summary"], ci_gate.ROUTE_GATED, SHOWN)
    return base, bad, failures, table


def gate_exit_code(report: dict) -> int:
    """Chạy đúng lệnh CI: `python eval/ci_gate.py <report> --route`; trả exit code thật."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "broken_route_eval.json"
        f.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        return subprocess.run([sys.executable, str(ROOT / "eval/ci_gate.py"), str(f), "--route"],
                              cwd=ROOT, capture_output=True).returncode


def main() -> int:
    _, bad, failures, table = compare()
    print(table)
    print("held-out accuracy (bản hỏng):", round(bad["splits"]["heldout"]["accuracy"], 3))
    code = gate_exit_code(bad)
    print(f"ci_gate --route exit code: {code}")
    ok = bool(failures) and code != 0
    print("CỔNG:", "FAIL (đúng kỳ vọng)" if ok else "PASS (SAI: cổng không bắt được regression)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
