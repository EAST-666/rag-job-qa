# -*- coding: utf-8 -*-
"""20 题自动评测：跑一遍、判一遍、算三类分数。

    python eval_20q.py                         全量 20 题（BM25）
    python eval_20q.py --retriever hybrid       BM25+向量 RRF（numpy 余弦）
    python eval_20q.py --retriever hybrid --backend faiss
    python eval_20q.py --retriever hybrid --engine langchain
    python eval_20q.py --cache --repeat 2       开 Redis 缓存跑两遍看命中率/P95

缓存口径：--cache 同时缓存「问题向量」和「整条问答对」，key = sha256(问题+topk)；
第二遍只做反序列化+判分，因此 P95 反映的是缓存命中路径的耗时，不包含 LLM。
"""
import argparse
import json
import time

from ragjob import cache as cache_mod
from ragjob.bm25 import BM25Index
from ragjob.corpus import build_chunks
from ragjob.generate import build_context, call_llm, load_api_key
from ragjob.judge import judge, load_questions


def pct(values, p):
    if not values:
        return 0
    vs = sorted(values)
    k = max(0, min(len(vs) - 1, int(round((p / 100) * (len(vs) - 1)))))
    return vs[k]


def build_index(args, chunks):
    index = BM25Index(chunks)
    if args.retriever != "hybrid":
        return index
    from ragjob.hybrid import HybridRetriever
    from ragjob.vector import VectorIndex
    vector = VectorIndex(chunks, backend=args.backend, use_cache=args.cache)
    if args.engine == "langchain":
        from ragjob.lc_retriever import build_lc_retriever
        vector = build_lc_retriever(chunks, vector)
    return HybridRetriever(index, vector)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="只跑某一类：A / B / C")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="eval_result.json")
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "hybrid"],
                    help="bm25=关键词单路；hybrid=BM25+向量 RRF 混合")
    ap.add_argument("--engine", default="legacy", choices=["legacy", "langchain"],
                    help="legacy=本地 VectorIndex；langchain=LangChain FAISS Retriever")
    ap.add_argument("--backend", default="numpy", choices=["numpy", "faiss"],
                    help="legacy 向量后端；langchain 引擎内部固定 FAISS")
    ap.add_argument("--cache", action="store_true", help="启用 Redis 问答对/向量缓存")
    ap.add_argument("--repeat", type=int, default=1, help="整套题重复跑几遍（配合 --cache 看命中率）")
    args = ap.parse_args()

    chunks = build_chunks(args.chunk, args.overlap)
    index = build_index(args, chunks)
    print(f"[配置] 切段={args.chunk} 重叠={args.overlap} topk={args.topk} ｜ {len(chunks)} 段"
          f" ｜ retriever={args.retriever} engine={args.engine} backend={args.backend}"
          f" cache={'on' if args.cache else 'off'}")

    items = load_questions()
    if args.only:
        items = [q for q in items if q["category"] == args.only.upper()]
    if args.limit:
        items = items[:args.limit]

    key = None if args.dry else load_api_key()
    passes = []
    records = []

    for p in range(max(1, args.repeat)):
        if args.cache:
            cache_mod.reset_stats()
        records, t_pass = [], time.perf_counter()
        for item in items:
            question = item["question"]
            t0 = time.perf_counter()
            qa_key = cache_mod.make_key("qa", question, args.topk) if args.cache else None
            cached = cache_mod.get(qa_key) if qa_key else None
            if cached:
                hits = [tuple(x) for x in cached["hits"]]
                context = cached["context"]
                answer, usage = cached["answer"], cached["usage"]
                ms_retrieval = 0
                ms_gen = 0
            else:
                t_ret = time.perf_counter()
                hits = index.search(question, args.topk)
                context = build_context(chunks, hits)
                ms_retrieval = (time.perf_counter() - t_ret) * 1000
                if args.dry:
                    ms_retrieval = (time.perf_counter() - t0) * 1000
                    print(f"{item['num']:2d} [{item['category']}] 检索 {ms_retrieval:4.0f} ms"
                          f" 上下文 {len(context):5d} 字")
                    continue
                t1 = time.perf_counter()
                answer, usage = call_llm(question, context, key)
                ms_gen = (time.perf_counter() - t1) * 1000
                if qa_key:
                    cache_mod.set(qa_key, {"hits": hits, "context": context,
                                           "answer": answer, "usage": usage})

            ok, detail = judge(answer, item["rule"], question, context, item["category"])
            records.append({"num": item["num"], "category": item["category"],
                            "question": question, "standard": item["standard"],
                            "answer": answer, "passed": ok, "detail": detail,
                            "cached": bool(cached),
                            "ms_retrieval": round(ms_retrieval), "ms_generate": round(ms_gen),
                            "ms_total": round((time.perf_counter() - t0) * 1000),
                            "input_tokens": usage.get("prompt_tokens")})

            mark = "PASS" if ok else ("REFUSE-MISS" if item["category"] == "B" else "FAIL")
            if p == 0:
                print(f"{item['num']:2d} [{item['category']}] {mark:11s} {detail[:36]:36s}"
                      f" 检索{ms_retrieval:4.0f}ms 生成{ms_gen:4.0f}ms"
                      f"{' CACHE' if cached else ''}")

        if args.dry:
            print(f"\n空跑完成，耗时 {time.perf_counter() - t_pass:.1f}s（没花钱）")
            return

        totals = [r["ms_total"] for r in records]
        info = {"pass": p + 1, "cache": cache_mod.stats() if args.cache else None,
                "ms_total_p50": pct(totals, 50), "ms_total_p95": pct(totals, 95),
                "ms_retrieval_p95": pct([r["ms_retrieval"] for r in records], 95),
                "ms_generate_p95": pct([r["ms_generate"] for r in records], 95),
                "wall_sec": round(time.perf_counter() - t_pass, 2),
                "total": f"{sum(r['passed'] for r in records)}/{len(records)}"}
        passes.append(info)
        print(f"[pass {p + 1}] {info['total']} 墙钟 {info['wall_sec']}s"
              f" 单题 P50 {info['ms_total_p50']}ms P95 {info['ms_total_p95']}ms"
              f" 检索P95 {info['ms_retrieval_p95']}ms 生成P95 {info['ms_generate_p95']}ms"
              + (f" 缓存命中率 {info['cache']['hit_rate']}" if info["cache"] else ""))

    summary = {}
    for cat in ("A", "B", "C"):
        sub = [r for r in records if r["category"] == cat]
        if sub:
            summary[cat] = (sum(r["passed"] for r in sub), len(sub))
            print(f"\n{cat} 类：{summary[cat][0]}/{summary[cat][1]}")
    total_pass = sum(r["passed"] for r in records)
    print(f"总计：{total_pass}/{len(records)}")
    if records:
        avg_in = sum(r["input_tokens"] or 0 for r in records) / len(records)
        print(f"平均输入 token：{avg_in:.0f}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": {"chunk": args.chunk, "overlap": args.overlap, "topk": args.topk,
                              "retriever": args.retriever, "engine": args.engine,
                              "backend": args.backend, "cache": args.cache},
                   "summary": {k: {"passed": v[0], "total": v[1]} for k, v in summary.items()},
                   "total": {"passed": total_pass, "n": len(records)},
                   "passes": passes, "records": records}, f, ensure_ascii=False, indent=1)
    print(f"已存 {args.out}")


if __name__ == "__main__":
    main()
