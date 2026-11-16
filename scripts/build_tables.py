"""Dựng lại data/tables/tables.json từ corpus mà không cần Chroma/Qdrant.

`scripts/ingest_documents.py` cũng ghi file này mỗi lần ingest; script ở đây dùng khi chỉ muốn
kiểm tra/refresh bảng (sửa corpus rồi rebuild) mà không đụng vector store.

  python scripts/build_tables.py
  python scripts/build_tables.py --check    # so file đang có với corpus, exit 1 nếu lệch
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ingest_documents import discover_lao_dong  # noqa: E402
from src.rag import tables  # noqa: E402

MANIFEST = Path("docs/corpus/corpus_manifest.yaml")
CORPUS = Path("data/raw/lao_dong")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--as-of", default="2026-11-16", help="mốc dựng chunk (không ảnh hưởng nội dung bảng)")
    p.add_argument("--check", action="store_true", help="chỉ so với file hiện có, không ghi")
    args = p.parse_args()

    registry = tables.build(discover_lao_dong(MANIFEST, CORPUS, args.as_of))
    payload = json.dumps(registry, ensure_ascii=False, indent=1)
    if args.check:
        current = tables.TABLES_PATH.read_text(encoding="utf-8") if tables.TABLES_PATH.exists() else ""
        if current != payload:
            print(f"LỆCH: {tables.TABLES_PATH} không khớp corpus — chạy lại không --check")
            sys.exit(1)
        print(f"OK: {len(registry['tables'])} bảng khớp {tables.TABLES_PATH}")
        return
    tables.TABLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tables.TABLES_PATH.write_text(payload, encoding="utf-8")
    print(f"{len(registry['tables'])} bảng → {tables.TABLES_PATH}")


if __name__ == "__main__":
    main()
