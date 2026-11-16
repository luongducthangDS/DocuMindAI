"""Dựng data/graph/article_lineage.json + communities.json từ index đang cấu hình (Chroma/Qdrant theo .env).

  python scripts/build_graphrag.py                 # dựng cả hai, tóm tắt cụm bằng LLM (cache theo nội dung)
  python scripts/build_graphrag.py --no-summary    # chỉ cấu trúc, không gọi LLM
  python scripts/build_graphrag.py --audit 40      # in mẫu ngẫu nhiên cạnh lineage để chấm tay

Chạy lại khi corpus đổi (ingest lại). Tóm tắt cụm không đổi thành viên thì lấy lại từ file cũ, không gọi LLM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.rag import graphrag, legal_graph  # noqa: E402
from src.rag.vector_backend import fetch_all_chunks, fetch_all_vectors, get_backend  # noqa: E402

MANIFEST = Path("docs/corpus/corpus_manifest.yaml")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--resolution", type=float, default=4.0)  # 67 cụm, lớn nhất 42 điều (đo 2026-11-10; 3.0: 55/63, 5.0: 77/36)
    p.add_argument("--no-summary", action="store_true")
    p.add_argument("--audit", type=int, default=0)
    p.add_argument("--pace", type=float, default=5.0, help="giây nghỉ giữa hai lời gọi LLM (Gemini free tier ~15 RPM)")
    args = p.parse_args()

    backend = get_backend()
    rows = fetch_all_chunks(backend)
    vectors = fetch_all_vectors(backend)
    nodes = [SimpleNamespace(text=t, metadata=m, node_id=i) for i, t, m in rows]
    legal_graph.build_index(nodes)

    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    pairs = graphrag.doc_lineage(manifest, {m["doc_id"] for _, _, m in rows})
    lineage = graphrag.match_articles(graphrag.first_chunks(rows), vectors, pairs)
    graphrag.GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    graphrag.LINEAGE_PATH.write_text(json.dumps(lineage, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"lineage: {len(lineage)} cặp điều trên {len(pairs)} cặp văn bản → {graphrag.LINEAGE_PATH}")
    if args.audit:
        random.seed(7)
        for e in sorted(random.sample(lineage, min(args.audit, len(lineage))), key=lambda e: e["score"]):
            print(f"  {e['score']:.2f} {e['old'][0]} Đ{e['old'][1]} → {e['new'][0]} Đ{e['new'][1]} | "
                  f"{e['old_title'][:50]} || {e['new_title'][:50]}")

    comms = graphrag.detect_communities(nodes, lineage, resolution=args.resolution)
    old = {}
    if graphrag.COMMUNITIES_PATH.exists():
        old = {c.get("hash"): c for c in json.loads(graphrag.COMMUNITIES_PATH.read_text(encoding="utf-8"))}
    generate = None
    if not args.no_summary:
        from src.rag.generator import gemini_generate
        generate = lambda prompt: gemini_generate(prompt, name="graphrag-summarize-community",
                                                  max_429_backoff_retries=3)
    flagged = 0
    for c in comms:
        c["hash"] = hashlib.sha1(graphrag.community_lines(c, limit=10_000).encode()).hexdigest()[:12]
        if c["hash"] in old and old[c["hash"]].get("label"):
            c.update({k: old[c["hash"]][k] for k in ("label", "summary", "issues")})
        elif generate:
            time.sleep(args.pace)
            try:
                c.update(graphrag.summarize(c, generate))
            except Exception as exc:  # một cụm lỗi không bỏ cả lượt dựng
                c.update({"label": "", "summary": "", "issues": [f"LLM lỗi: {exc}"[:200]]})
        flagged += bool(c.get("issues"))
    graphrag.COMMUNITIES_PATH.write_text(json.dumps(comms, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes = [len(c["members"]) for c in comms]
    print(f"communities: {len(comms)} cụm (lớn nhất {max(sizes)}, trung vị {sorted(sizes)[len(sizes) // 2]}), "
          f"{sum(len(c['docs']) > 1 for c in comms)} cụm xuyên văn bản, {flagged} cụm có issues "
          f"→ {graphrag.COMMUNITIES_PATH}")


if __name__ == "__main__":
    main()
