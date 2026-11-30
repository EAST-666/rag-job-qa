# -*- coding: utf-8 -*-
"""LangChain 检索分支：用 langchain_community 的 FAISS VectorStore + 自定义 Retriever。

设计目标：不替换原链路，只提供 `--engine langchain` 分支；检索结果与本地
`VectorIndex(backend="faiss")` 等价（同一批归一化向量、同一 IndexFlatIP），
所以 eval_20q 的分数不应变化。

为什么还要自定义 Retriever：项目要求「同一岗位最多 max_per_job 段」和
「返回 (score, chunk_index)」这两个接口，LangChain 默认 retriever 不提供，
所以在 BaseRetriever 外面包一层 search()，HybridRetriever 可以无感复用。
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

from . import config
from .vector import VectorIndex


class FastEmbedEmbeddings(Embeddings):
    """把现有 VectorIndex 的 fastembed 编码器适配成 LangChain Embeddings（已归一化）。"""

    def __init__(self, vector: VectorIndex):
        self.vector = vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[float(x) for x in self.vector.encode(t)] for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return [float(x) for x in self.vector.encode(text)]


class ChunkFAISSRetriever(BaseRetriever):
    """LangChain FAISS 之上的薄封装：保留 (score, idx) 与 max_per_job 语义。"""

    vectorstore: Any
    chunks: List[Dict]
    max_per_job: int = 1

    def search(self, query: str, k: int = None, max_per_job: int = None) -> List[Tuple[float, int]]:
        k = config.TOP_K if k is None else k
        max_per_job = self.max_per_job if max_per_job is None else max_per_job
        pool = min(len(self.chunks), max(k * 5, 50))
        pairs = self.vectorstore.similarity_search_with_score(query, k=pool)
        picked, seen = [], {}
        for doc, score in pairs:
            idx = int(doc.metadata["idx"])
            title = doc.metadata["title"]
            if seen.get(title, 0) >= max_per_job:
                continue
            seen[title] = seen.get(title, 0) + 1
            picked.append((float(score), idx))
            if len(picked) >= k:
                break
        return picked

    def _get_relevant_documents(self, query: str, *,
                                run_manager: Optional[CallbackManagerForRetrieverRun] = None) -> List[Document]:
        docs = []
        for score, idx in self.search(query, config.TOP_K):
            c = self.chunks[idx]
            docs.append(Document(page_content=c["text"],
                                 metadata={"idx": idx, "score": score, "title": c["title"],
                                           "src": c.get("src", "")}))
        return docs


def build_lc_retriever(chunks: List[Dict], vector: VectorIndex = None) -> ChunkFAISSRetriever:
    """用现成向量建 LangChain FAISS（不重复编码），返回自定义 Retriever。"""
    vector = vector or VectorIndex(chunks, backend="numpy")
    embeddings = FastEmbedEmbeddings(vector)
    metadatas = [{"idx": i, "title": c["title"], "src": c.get("src", "")} for i, c in enumerate(chunks)]
    text_embeddings = [(c["text"], np.asarray(vector.emb[i], dtype="float32"))
                       for i, c in enumerate(chunks)]
    store = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embeddings,
        metadatas=metadatas,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        normalize_L2=False,  # 向量在 VectorIndex 里已归一化，再归一化无意义且会告警
    )
    return ChunkFAISSRetriever(vectorstore=store, chunks=chunks,
                               max_per_job=config.MAX_PER_JOB)
