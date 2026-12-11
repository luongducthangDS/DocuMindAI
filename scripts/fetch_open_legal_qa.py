"""Tải 2 bộ QA pháp luật Việt Nam mở (HuggingFace) làm ứng viên gold độc lập.

Nguồn + licence: docs/corpus/open_legal_qa.md. Dữ liệu ghi ra --out (NGOÀI repo, không commit).
Nhãn do máy lọc theo từ khoá, `reviewed: false` — người phải duyệt trước khi tính số chính thức.

    python scripts/fetch_open_legal_qa.py --out D:/github/01-ai-engineering/_night/cache/DocuMindAI/open_qa
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import requests

DANG = "https://huggingface.co/datasets/Dang-DN-VN/vietnamese-legal-qa-mini-300/resolve/main/{}.jsonl"  # MIT
NAM = "https://datasets-server.huggingface.co/rows?dataset=NamSyntax/Vietnamese-Legal-QA-RAG&config=default&split=train&offset={}&length=100"  # Apache-2.0

# Từ khoá chủ đề của corpus lao động – BHXH – việc làm (khớp trên câu hỏi, không dấu thì bỏ qua).
LABOR_KW = ("lao động", "bảo hiểm xã hội", "bảo hiểm thất nghiệp", "việc làm", "tiền lương", "lương tối thiểu",
            "nghỉ hưu", "thất nghiệp", "thai sản", "thử việc", "nghỉ phép", "công đoàn")


def is_labor(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in LABOR_KW)


def build_candidates(dang_rows: list[dict], nam_rows: list[dict]) -> dict:
    """Dang: câu lao động/BHXH → ứng viên `answer` (có đáp án mẫu, KHÔNG có điều khoản gốc).
    Nam: toàn bộ hỏi về môi trường/doanh nghiệp → ứng viên `out_of_scope` với corpus này,
    bỏ câu có từ khoá lao động (câu hỏi nhắc tiền lương/người lao động trong luật doanh nghiệp là mơ hồ)."""
    answer = [
        {"id": f"oq_d{i:03d}", "question": r["instruction"].strip(), "ground_truth": r["output"].strip(),
         "expected_behavior": "answer", "source_dataset": "Dang-DN-VN/vietnamese-legal-qa-mini-300"}
        for i, r in enumerate(dang_rows) if is_labor(r["instruction"])
    ]
    oos = [
        {"id": f"oq_n{i:03d}", "question": r["question"].strip(), "expected_behavior": "out_of_scope",
         "source_dataset": "NamSyntax/Vietnamese-Legal-QA-RAG"}
        for i, r in enumerate(nam_rows)
        if not is_labor(r["question"] + " " + " ".join(r["ground_truth_context"]))
    ]
    return {"answer": answer, "out_of_scope": oos}


def _get(url: str) -> requests.Response:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path, help="thư mục ngoài repo")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    dang_raw = b"".join(_get(DANG.format(s)).content for s in ("train", "val"))
    dang_rows = [json.loads(line) for line in dang_raw.decode("utf-8").splitlines() if line.strip()]
    nam_rows, offset = [], 0
    while True:
        rows = _get(NAM.format(offset)).json()["rows"]
        if not rows:
            break
        nam_rows += [r["row"] for r in rows]
        offset += len(rows)

    cand = build_candidates(dang_rows, nam_rows)
    meta = {"reviewed": False, "note": "lọc tự động theo từ khoá, chưa ai duyệt nhãn",
            "dang_sha256": hashlib.sha256(dang_raw).hexdigest(),
            "counts": {"dang_total": len(dang_rows), "nam_total": len(nam_rows),
                       "answer": len(cand["answer"]), "out_of_scope": len(cand["out_of_scope"])}}
    (out / "open_legal_qa.json").write_text(
        json.dumps({"_meta": meta, **cand}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta["counts"]))


if __name__ == "__main__":
    main()
