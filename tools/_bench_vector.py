# -*- coding: utf-8 -*-
"""向量后端微基准：numpy 全量 argsort vs FAISS IndexFlatIP（761 段，512 维）。

测两段：
- search_only：固定好查询向量，只比「打分 + 选 top-k」；
- end2end：包含 fastembed 查询编码（实际线上的路径）。
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragjob.corpus import build_chunks
from ragjob.vector import VectorIndex

questions = [
    "提到 Python 的岗位有多少条？",
    "杭州 AI 应用开发岗一般要求什么技能？",
    "哪个渠道贡献的岗位最多？",
    "硕士学历的岗位占比多少？",
    "有实习机会的岗位多吗？",
]

chunks = build_chunks()
out = {}
for backend in ("numpy", "faiss"):
    vec = VectorIndex(chunks, backend=backend)
    qs = [vec.encode(q) for q in questions]
    # search-only
    t = []
    for _ in range(60):
        for q in qs:
            t0 = time.perf_counter()
            if backend == "faiss":
                vec.index.search(np.ascontiguousarray(q.reshape(1, -1)), 50)
            else:
                vec.emb @ q
            t.append((time.perf_counter() - t0) * 1000)
    search_ms = [statistics.mean(t), sorted(t)[int(len(t) * 0.95)]]
    # end2end（含编码，实测会调用 fastembed）
    t2 = []
    for _ in range(6):
        for q in questions:
            t0 = time.perf_counter()
            vec.search(q, 5)
            t2.append((time.perf_counter() - t0) * 1000)
    out[backend] = {"search_only_mean_ms": round(search_ms[0], 3),
                    "search_only_p95_ms": round(search_ms[1], 3),
                    "end2end_mean_ms": round(statistics.mean(t2), 2),
                    "end2end_p95_ms": round(sorted(t2)[int(len(t2) * 0.95)], 2)}
    print(backend, out[backend])

import json

# 合成规模测试：761 段太小，看不出 FAISS 的架构差别；用 5 万条 512 维随机向量
# 只看「打分 + top-50」这一段，明确标注是合成数据、不代表真实语料。
import faiss
rng = np.random.default_rng(0)
N, D = 50000, 512
big = rng.standard_normal((N, D)).astype("float32")
big /= np.linalg.norm(big, axis=1, keepdims=True)
idx = faiss.IndexFlatIP(D)
idx.add(big)
qs = rng.standard_normal((20, D)).astype("float32")
qs /= np.linalg.norm(qs, axis=1, keepdims=True)

t = []
for q in qs:
    t0 = time.perf_counter()
    big @ q
    t.append((time.perf_counter() - t0) * 1000)
np_ms = statistics.mean(t)
t = []
for q in qs:
    t0 = time.perf_counter()
    idx.search(np.ascontiguousarray(q.reshape(1, -1)), 50)
    t.append((time.perf_counter() - t0) * 1000)
fa_ms = statistics.mean(t)
out["synthetic_50k"] = {"numpy_matmul_ms": round(np_ms, 3),
                        "faiss_ms": round(fa_ms, 3),
                        "note": "5 万条随机向量，仅测打分+top-50，合成数据"}
print("synthetic 50k", out["synthetic_50k"])

(Path(__file__).resolve().parent.parent / "data" / "bench_vector.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
