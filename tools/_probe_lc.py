# -*- coding: utf-8 -*-
"""临时探针：对比本地 FAISS 与 LangChain FAISS 的 top-5 是否一致。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragjob.corpus import build_chunks
from ragjob.vector import VectorIndex
from ragjob.lc_retriever import build_lc_retriever

chunks = build_chunks()
vec = VectorIndex(chunks, backend="faiss")
lc = build_lc_retriever(chunks, vec)

qs = ["提到 Python 的岗位有多少条？", "杭州 AI 应用开发岗一般要求什么技能？",
      "哪个渠道贡献的岗位最多？"]
for q in qs:
    a = [i for _s, i in vec.search(q, 5)]
    b = [i for _s, i in lc.search(q, 5)]
    print(q)
    print("  local ", a)
    print("  lc    ", b)
    print("  same  ", a == b)
