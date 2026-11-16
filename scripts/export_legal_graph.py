"""
scripts/export_legal_graph.py — xuất knowledge graph của corpus ra JSON để xem / soát lỗi.

Hai tầng:
  • văn bản — thay thế / sửa đổi / hướng dẫn (manifest; "hướng dẫn" của nghị định, thông tư còn suy từ
    tên văn bản "Quy định chi tiết … của Luật X", giải X theo thời kỳ như dẫn chiếu)
  • điều — dẫn chiếu "Điều N của <văn bản>" trích từ văn bản chunk (src/rag/legal_graph.py)

Đồ thị truy hồi dùng được dựng lại từ corpus lúc khởi động (graph_expand > 0); file này chỉ để xem,
không phải nguồn dữ liệu — đừng commit bản xuất.

Usage:
  python scripts/export_legal_graph.py --out legal_graph.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

import yaml  # noqa: E402

from src.ingestion.manifest import load_manifest  # noqa: E402
from src.rag import legal_graph as LG  # noqa: E402
from src.rag.vector_backend import fetch_all_chunks, get_backend  # noqa: E402

_GUIDES_RE = re.compile(r"(?:Quy định chi tiết|hướng dẫn)[^\n]*?của\s+((?:Bộ luật|Luật)\s+[^,;()\n]+?)(?:\s+về\s|$)", re.IGNORECASE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=_REPO / "docs/corpus/corpus_manifest.yaml")
    args = ap.parse_args()

    chunks = fetch_all_chunks(get_backend())
    nodes = [SimpleNamespace(text=t, metadata=m, node_id=i) for i, t, m in chunks]
    LG.build_index(nodes)
    # Văn bản của corpus = danh sách chốt mà loader trả về; sửa đổi lấy từ khối máy đọc
    # (in_place_amended_clauses) — manifest cấm parse `sua_doi_boi`: nó có cả bản ghi PHỦ ĐỊNH
    # ("41/2024/QH15 — KHÔNG sửa BLLĐ", hieu_luc_tu N/A). thay_the / huong_dan_cho chưa có bản máy
    # đọc nên đọc thẳng YAML, chỉ cho văn bản trong corpus.
    corpus = load_manifest(args.manifest)
    raw = {d["doc_id"]: d for d in yaml.safe_load(args.manifest.read_text(encoding="utf-8"))["documents"]}
    by_so_hieu = {e.so_hieu: e.doc_id for e in corpus.values()}

    documents, doc_edges = [], []
    for doc_id, e in corpus.items():
        d = raw.get(doc_id, {})
        documents.append({"id": doc_id, "so_hieu": e.so_hieu, "ten": e.ten, "loai": e.loai,
                          "hieu_luc": e.ngay_hieu_luc, "het_hieu_luc": e.het_hieu_luc_tu, "trang_thai": e.trang_thai})
        for s in d.get("thay_the") or []:
            doc_edges.append({"src": doc_id, "dst": by_so_hieu.get(s, s), "kind": "thay_thế", "external": s not in by_so_hieu})
        # loai_sua "het_hieu_luc": khoản đi sửa một luật đã bị thay, hết hiệu lực cùng luật đó (BLLĐ Điều 219
        # khoản 1 khi 41/2024 thay 58/2014) — không phải sửa nội dung.
        groups: dict[tuple[str, str], int] = defaultdict(int)
        for a in e.in_place_amended_clauses:
            if a.amended_by_doc:
                groups[(a.amended_by_doc, "làm_hết_hiệu_lực" if a.loai_sua == "het_hieu_luc" else "sửa_đổi")] += 1
        for (s, kind), n in sorted(groups.items()):
            doc_edges.append({"src": by_so_hieu.get(s, s), "dst": doc_id, "kind": kind, "n_khoan": n,
                              "external": s not in by_so_hieu})
        for s in d.get("huong_dan_cho") or []:
            doc_edges.append({"src": doc_id, "dst": by_so_hieu.get(s, s), "kind": "hướng_dẫn", "external": s not in by_so_hieu})
        m = _GUIDES_RE.search(e.ten)
        if m and e.loai not in ("Luật", "Bộ luật"):
            target = LG._resolve(m.group(1), doc_id, e.ngay_hieu_luc or "")
            if target and target != doc_id:
                doc_edges.append({"src": doc_id, "dst": target, "kind": "hướng_dẫn", "external": False})

    titles = {}
    for n in nodes:
        key = (n.metadata.get("doc_id"), LG._dieu(n.metadata))
        if key[1] is not None and key not in titles:
            titles[key] = n.metadata.get("dieu_tieu_de") or ""
    art_edges: dict[tuple, dict] = {}
    for n in nodes:
        src = (n.metadata.get("doc_id"), LG._dieu(n.metadata))
        if src[1] is None:
            continue
        for dst in LG.references(n.text, n.metadata):
            e = art_edges.setdefault((src, dst), {"n": 0})
            e["n"] += 1
    indeg = defaultdict(int)
    for (_, dst), e in art_edges.items():
        indeg[dst] += e["n"]

    out = {
        "documents": documents,
        "document_edges": doc_edges,
        "articles": [{"id": f"{d}#{a}", "doc": d, "dieu": a, "tieu_de": t, "in_degree": indeg.get((d, a), 0)}
                     for (d, a), t in sorted(titles.items(), key=lambda x: (x[0][0], x[0][1]))],
        "article_edges": [{"src": f"{s[0]}#{s[1]}", "dst": f"{t[0]}#{t[1]}", "n": e["n"]}
                          for (s, t), e in sorted(art_edges.items())],
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(documents)} văn bản, {len(doc_edges)} quan hệ văn bản, {len(out['articles'])} điều, "
          f"{len(out['article_edges'])} cạnh dẫn chiếu (cùng văn bản {sum(1 for e in out['article_edges'] if e['src'].split('#')[0] == e['dst'].split('#')[0])}) → {args.out}")


if __name__ == "__main__":
    main()
