# -*- coding: utf-8 -*-
"""命令行问答：统计类问题走 SQL，其余走 RAG（默认不调 LLM，只回检索结果）。

    python tools/ask.py "提到 Python 的岗位有多少条？"
    python tools/ask.py "杭州 AI 应用岗一般要什么技能？" --llm
    python tools/ask.py "薪资最高的岗位是什么？" --dataset boss_1207
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragjob.bm25 import BM25Index
from ragjob.corpus import build_chunks
from ragjob.generate import load_api_key
from ragjob.hybrid import HybridRetriever
from ragjob.qa import answer
from ragjob.vector import VectorIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--dataset", default="w2_230")
    ap.add_argument("--llm", action="store_true", help="非统计类问题调用 LLM 生成答案")
    ap.add_argument("--no-stats", action="store_true", help="关闭统计路由，强制走 RAG")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    chunks = build_chunks()
    retriever = HybridRetriever(BM25Index(chunks), VectorIndex(chunks, backend="faiss"))
    key = load_api_key() if args.llm else None
    res = answer(args.question, retriever, chunks, key=key,
                 stats_route=not args.no_stats, dataset=args.dataset)

    print(f"[route] {res['route']}")
    if res["route"] == "sql":
        print(f"[sql] {res.get('sql')}")
        print(f"[intent] {res['intent']}")
    else:
        for rank, (score, idx) in enumerate(res["hits"][:args.topk], 1):
            c = chunks[idx]
            print(f"[{rank}] {score:.4f} {c['title']} / {c.get('company', '')} / {c.get('src', '')}")
    print()
    print(res["answer"] or "（未调用 LLM，仅返回检索结果）")


if __name__ == "__main__":
    main()
