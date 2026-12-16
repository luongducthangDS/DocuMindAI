"""Eval cấp agent chạy offline: định tuyến intent (cổng so baseline) và hiệu chỉnh LLM-judge (κ)."""
import csv
import json
from pathlib import Path

import pytest

from eval import ci_gate, judge_calibration as jc, route_eval

ROOT = Path(__file__).resolve().parent.parent
VALID = {"simple_qa", "compare", "summarize", "report", "compliance_check", "smalltalk", "out_of_scope",
         "false_premise", "version_compare", "eligibility", "table_lookup", "calculate"}


def _row(label, pred, route="cue"):
    return {"id": "x", "question": "q", "label": label, "pred": pred, "route": route}


def test_score_hand_computed():
    # a→a, a→b, b→b, b→b, b→a  (route của 1 câu cần LLM)
    rows = [_row("a", "a"), _row("a", "b"), _row("b", "b"), _row("b", "b"), _row("b", "a", "llm_needed")]
    r = route_eval.score(rows)
    assert r["summary"]["accuracy"] == pytest.approx(3 / 5)
    assert r["summary"]["accuracy_fast_path"] == pytest.approx(3 / 4)
    assert r["summary"]["fast_path_coverage"] == pytest.approx(4 / 5)
    assert r["per_label"]["a"]["precision"] == pytest.approx(1 / 2)  # dự đoán a: 2, đúng 1
    assert r["per_label"]["a"]["recall"] == pytest.approx(1 / 2)
    assert r["per_label"]["b"]["precision"] == pytest.approx(2 / 3)
    assert r["per_label"]["b"]["recall"] == pytest.approx(2 / 3)
    assert r["confusion"] == {"a": {"a": 1, "b": 1}, "b": {"b": 2, "a": 1}}
    assert len(r["errors"]) == 2


def test_labels_file_is_wellformed_and_unreviewed():
    d = json.loads(route_eval.LABELS.read_text(encoding="utf-8"))
    ids = [(x["source"], x["id"]) for x in d["labels"]]
    assert len(ids) == len(set(ids))
    assert {x["label"] for x in d["labels"]} <= VALID
    assert all(x["reviewed"] is False for x in d["labels"])  # nhãn do agent gán, chưa ai duyệt
    assert all(x["offline"] is (x["label"] not in ("out_of_scope", "smalltalk")) for x in d["labels"])


def test_route_accuracy_does_not_regress_vs_baseline():
    base = json.loads(route_eval.BASELINE.read_text(encoding="utf-8"))
    new = route_eval.run()
    assert new["meta"]["n_scored"] == base["meta"]["n_scored"], "đổi bộ nhãn thì cập nhật baseline cùng PR"
    failures, table = ci_gate.gate(new["summary"], base["summary"], ci_gate.ROUTE_GATED,
                                   ["accuracy", "accuracy_fast_path", "fast_path_coverage"])
    assert not failures, table


def test_route_gate_flags_a_drop_beyond_tolerance():
    base = {"accuracy": 0.90}
    assert ci_gate.gate({"accuracy": 0.89}, base, ci_gate.ROUTE_GATED, ["accuracy"])[0] == []
    assert ci_gate.gate({"accuracy": 0.87}, base, ci_gate.ROUTE_GATED, ["accuracy"])[0]


def test_cohen_kappa_hand_computed():
    # both1=4, human1/judge0=2, human0/judge1=1, both0=3 → po=.7, pe=.6*.5+.4*.5=.5 → κ=.4
    human = [1] * 4 + [1] * 2 + [0] * 1 + [0] * 3
    judge = [1] * 4 + [0] * 2 + [1] * 1 + [0] * 3
    r = jc.agreement(human, judge)
    assert r["kappa"] == pytest.approx(0.4)
    assert r["percent_agreement"] == pytest.approx(0.7)
    assert jc.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert jc.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert jc.cohen_kappa([1, 1, 1], [1, 1, 1]) is None  # pe = 1


def test_load_pairs_joins_judge_by_id_and_skips_blanks(tmp_path):
    p = tmp_path / "l.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["id", "human_label"])
        w.writeheader()
        w.writerows([{"id": "a", "human_label": "1"}, {"id": "b", "human_label": "0"},
                     {"id": "c", "human_label": ""}, {"id": "d", "human_label": "1"}])
    rows = [{"id": i, "arms": {"pre_filter": {"faithfulness": f}}} for i, f in
            (("a", 1.0), ("b", 0.5), ("c", 1.0), ("d", None))]
    h, j, sk = jc.load_pairs(p, rows, "pre_filter", 1.0)
    assert (h, j) == ([1, 0], [1, 0]) and sk == {"unlabelled": 1, "judge_none": 1}


def test_sample_is_deterministic_and_committed_csv_has_no_human_labels():
    rep = json.loads(jc.REPORT.read_text(encoding="utf-8"))["rows"]
    gold = json.loads(jc.GOLD.read_text(encoding="utf-8"))
    a, b = jc.sample(gold, rep), jc.sample(gold, rep)
    assert [g["id"] for g in a] == [g["id"] for g in b] and len(a) == 50 == len({g["id"] for g in a})
    with open(jc.TODO, encoding="utf-8-sig", newline="") as f:
        todo = list(csv.DictReader(f))
    assert [r["id"] for r in todo] == [g["id"] for g in a]  # CSV commit khớp seed
    assert all(r["human_label"] == "" for r in todo)  # nhãn người do chủ repo điền, không phải agent
    assert "judge_score" not in todo[0] and "faithfulness" not in todo[0]  # chấm mù


def test_route_cues_from_d1():
    from src.agent.graph import fast_route
    # tiền đề chờ xác nhận cuối câu → false_premise
    assert fast_route("Hợp đồng xác định thời hạn chỉ được ký tối đa 24 tháng, đúng không?")[0] == "false_premise"
    # số năm trong câu tra cứu thường không còn bị bắt là compliance_check
    assert fast_route("Người đã đóng 14 năm 8 tháng có được đóng một lần cho số tháng còn thiếu không?")[0] != "compliance_check"
    # tình huống có số + "có vi phạm" thắng table_lookup
    assert fast_route("Doanh nghiệp vùng I trả 5.200.000 đồng/tháng, mức này có vi phạm quy định về lương tối thiểu không?")[0] == "compliance_check"


def test_route_split_is_disjoint_and_covers_labels():
    sp = json.loads(route_eval.SPLIT.read_text(encoding="utf-8"))
    ids = {x["id"] for x in json.loads(route_eval.LABELS.read_text(encoding="utf-8"))["labels"]}
    assert not set(sp["dev"]) & set(sp["heldout"]) and set(sp["dev"]) | set(sp["heldout"]) == ids


def test_route_heldout_does_not_regress_vs_baseline():
    base = json.loads(route_eval.BASELINE.read_text(encoding="utf-8"))["splits"]["heldout"]["accuracy"]
    assert route_eval.run()["splits"]["heldout"]["accuracy"] >= base - 0.02


def test_gate_fails_on_deliberately_broken_cue_rule():
    from scripts import demo_regression as d

    base, bad, failures, _ = d.compare()
    assert bad["summary"]["accuracy"] < base["summary"]["accuracy"] - 0.02
    assert failures and d.gate_exit_code(bad) != 0
    assert route_eval.run()["summary"]["accuracy"] == base["summary"]["accuracy"]  # monkeypatch đã hoàn lại
