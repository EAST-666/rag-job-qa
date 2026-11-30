# -*- coding: utf-8 -*-
"""向量检索：fastembed + bge-small-zh-v1.5，CPU 就能跑。

两个后端，接口完全一致（search 返回 [(score, chunk_index)]）：
- numpy：原来手写余弦（emb 已归一化，内积即余弦），保留作对照；
- faiss：IndexFlatIP + 归一化向量，内积检索，索引落盘 data/faiss_230.index。

为什么默认 faiss：761 段时两者速度都够，但 FAISS 的 top-k 用 C++ 堆选，
段数涨到万级后 numpy 全量 argsort 是 O(N log N)，FAISS 是 O(N) + 堆；接口不变，
所以只加 backend 开关，不改调用方。
"""
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import config

# 国内直连 huggingface 基本下不动，用镜像；模型缓存放 D 盘，避免 %TEMP% 被清理后重下
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("FASTEMBED_CACHE_PATH", r"D:\bangong\fastembed-cache")

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 注意：不要在这里固化路径。config.VECTOR_CACHE 会被上层改（切语料），
# 之前写成模块级常量，导致「全量」的向量被写进 W2 的缓存文件里。
BUILD_META = config.ROOT / "data" / "vector_build_meta.json"


class VectorIndex:
    """一键编码 + 缓存；接口形状与 BM25Index.search 保持一致，方便融合。"""

    def __init__(self, chunks: List[Dict], model_name: str = MODEL_NAME,
                 cache_path: Path = None, backend: str = None,
                 faiss_path: Path = None, use_cache: bool = False):
        from fastembed import TextEmbedding

        self.chunks = chunks
        self.use_cache = use_cache
        self.backend = (backend or getattr(config, "VECTOR_BACKEND", "numpy")).lower()
        self.model = TextEmbedding(model_name=model_name)
        cache = Path(cache_path or config.VECTOR_CACHE)
        self.faiss_path = Path(faiss_path or config.FAISS_INDEX)
        t0 = time.perf_counter()

        emb = None
        if cache.exists():
            saved = np.load(cache)
            if saved.shape[0] == len(chunks):
                emb = saved
        rebuilt = emb is None
        if rebuilt:
            texts = [c["text"] for c in chunks]
            emb = np.array(list(self.model.embed(texts, batch_size=64)), dtype="float32")
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)

        # 归一化之后，内积就等于余弦相似度
        norms = np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
        self.emb = emb / norms
        self.index = None
        if self.backend == "faiss":
            self._build_faiss()

        if rebuilt:
            meta = {"chunks": len(chunks), "dim": int(emb.shape[1]),
                    "embed_sec": round(time.perf_counter() - t0, 2),
                    "cache": str(cache), "backend": self.backend,
                    "model": model_name}
            BUILD_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[vector] 重建 {len(chunks)} 段，耗时 {meta['embed_sec']}s -> {cache}")

    def _build_faiss(self):
        import faiss
        # 注意：faiss 的 C++ FileIOWriter 打不开含中文的 Windows 路径（本项目在「求职」下），
        # 所以用 serialize_index 拿 bytes，再用 Python 的文件 IO 落盘，规避编码问题。
        if self.faiss_path.exists():
            try:
                idx = faiss.deserialize_index(np.frombuffer(self.faiss_path.read_bytes(), dtype="uint8"))
                if idx.ntotal == len(self.chunks):
                    self.index = idx
                    return
            except Exception as exc:  # 索引损坏/版本不一致就重建
                print(f"[vector] FAISS 索引读取失败，重建：{exc}")
        idx = faiss.IndexFlatIP(self.emb.shape[1])
        idx.add(np.ascontiguousarray(self.emb))
        self.faiss_path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss_path.write_bytes(faiss.serialize_index(idx).tobytes())
        self.index = idx

    def encode(self, text: str) -> np.ndarray:
        if self.use_cache:
            from . import cache
            key = cache.make_key("vec", text)
            saved = cache.get(key)
            if saved is not None:
                return np.asarray(saved, dtype="float32")
        vec = np.array(list(self.model.embed([text]))[0], dtype="float32")
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
        if self.use_cache:
            from . import cache
            cache.set(cache.make_key("vec", text), [float(x) for x in vec])
        return vec

    def scores(self, query: str) -> np.ndarray:
        return self.emb @ self.encode(query)

    def _topk(self, query: str, pool: int):
        q = self.encode(query)
        if self.backend == "faiss":
            sims, idxs = self.index.search(np.ascontiguousarray(q.reshape(1, -1)), pool)
            return [float(s) for s in sims[0]], [int(i) for i in idxs[0]]
        scores = self.emb @ q
        order = np.argsort(-scores)[:pool]
        return [float(scores[i]) for i in order], [int(i) for i in order]

    def search(self, query: str, k: int = None, max_per_job: int = None) -> List[Tuple[float, int]]:
        """返回 [(score, chunk_index)]，同一岗位最多 max_per_job 段。"""
        k = config.TOP_K if k is None else k
        max_per_job = config.MAX_PER_JOB if max_per_job is None else max_per_job
        pool = min(len(self.chunks), max(k * 5, 50))
        sims, idxs = self._topk(query, pool)
        picked, per_title = [], Counter()
        for score, idx in zip(sims, idxs):
            if idx < 0 or score <= 0:
                continue
            title = self.chunks[idx]["title"]
            if per_title[title] >= max_per_job:
                continue
            per_title[title] += 1
            picked.append((score, idx))
            if len(picked) >= k:
                break
        return picked
