# -*- coding: utf-8 -*-
"""为合并语料（W2 + BossHunter）建向量与 FAISS 索引，并落盘报告。"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("RAG_CORPUS", str(ROOT / "data" / "corpus_all.json"))
os.environ.setdefault("RAG_VECTOR_CACHE", str(ROOT / "data" / "vectors_all.npy"))
os.environ.setdefault("RAG_FAISS_INDEX", str(ROOT / "data" / "faiss_all.index"))

from ragjob.corpus import build_chunks  # noqa: E402
from ragjob.vector import VectorIndex     # noqa: E402


def main():
    t0 = time.perf_counter()
    chunks = build_chunks()
    t1 = time.perf_counter()
    idx = VectorIndex(chunks, backend="faiss")
    t2 = time.perf_counter()
    out = {"chunks": len(chunks), "jobs": len({(c["title"], c["company"]) for c in chunks}),
           "chunk_sec": round(t1 - t0, 1), "encode_sec": round(t2 - t1, 1),
           "total_sec": round(t2 - t0, 1), "backend": "faiss",
           "vectors": str(ROOT / "data" / "vectors_all.npy"),
           "index": str(ROOT / "data" / "faiss_all.index")}
    (ROOT / "data" / "build_meta_index_all.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
