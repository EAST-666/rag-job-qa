# -*- coding: utf-8 -*-
"""统计类问题复跑：改前（检索+LLM）vs 改后（SQL 字段索引路由）。

题源：data/questions_50.json 的 A 类 agg 题（num>20，共 15 条）。
gold 重算：原 410 条语料已丢失，这 15 题的标准答案在 230 条实存子集上按同一语义
（文本命中/字段/渠道最多）用纯 Python 重算，不由 SQL 引擎生成，避免自证。

用法：
    python tools/eval_stats.py --arms sql                 # 只跑改后（快、确定）
    python tools/eval_stats.py --arms bm25 vector sql     # 改前两条 + 改后
    python tools/eval_stats.py --arms all --limit 3       # 试用
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragjob import config  # noqa: E402
from ragjob.corpus import build_chunks  # noqa: E402
from ragjob.generate import build_context, call_llm, load_api_key  # noqa: E402
from ragjob.judge import judge  # noqa: E402
from ragjob.stats import detect_intent, py_count, run_intent  # noqa: E402


def load_agg_questions(limit: int = 0):
    data = json.loads((ROOT / "data" / "questions_50.json").read_text(encoding="utf-8"))
    items = data["questions"] if isinstance(data, dict) else data
    items = [q for q in items if q.get("category") == "A" and q.get("num", 0) > 20]
    if limit:
        items = items[:limit]
    return items


def load_jd_rows():
    return [json.loads(l) for l in (ROOT / "data" / "jds.jsonl").read_text(encoding="utf-8").splitlines()]


def build_retriever(arm: str, chunks):
    from ragjob.bm25 import BM25Index
    bm25 = BM25Index(chunks)
    if arm == "bm25":
        return bm25
    if arm == "vector":
        from ragjob.vector import VectorIndex
        return VectorIndex(chunks)
    if arm == "hybrid":
        from ragjob.hybrid import HybridRetriever
        from ragjob.vector import VectorIndex
        return HybridRetriever(bm25, VectorIndex(chunks))
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["sql"],
                    choices=["bm25", "vector", "hybrid", "sql", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "data" / "eval_stats.json"))
    ap.add_argument("--db-url", default=None)
    args = ap.parse_args()
    arms = ["bm25", "vector", "hybrid", "sql"] if args.arms == ["all"] else args.arms

    items = load_agg_questions(args.limit)
    rows = load_jd_rows()
    print(f"[题] {len(items)} 条统计题（230 口径重算 gold）")

    gold = []
    for item in items:
        intent = detect_intent(item["question"])
        if intent is None:
            gold.append({"num": item["num"], "question": item["question"], "intent": None})
            continue
        n, total, pct = py_count(rows, intent)
        gold.append({"num": item["num"], "question": item["question"], "intent": intent,
                     "n": n, "total": total, "pct": pct,
                     "rule": {"all": [str(n)], "any": [f"{pct:.1f}"]},
                     "standard_410": item.get("standard", "")})
        print(f"  {item['num']:2d} {intent['kind']:12s} n={n:3d} pct={pct:5.1f}% "
              f"{item['question'][:38]}")

    need_retrieval = any(a in ("bm25", "vector", "hybrid") for a in arms)
    chunks = build_chunks() if need_retrieval else []
    if need_retrieval:
        print(f"[配置] {len(chunks)} 段（含统计汇总）")
    key = load_api_key() if need_retrieval else None

    report = {"gold": gold, "arms": {}, "chunks": len(chunks)}
    for arm in arms:
        recs = []
        index = build_retriever(arm, chunks) if arm != "sql" else None
        t0 = time.perf_counter()
        for item, g in zip(items, gold):
            t1 = time.perf_counter()
            if arm == "sql":
                if g["intent"] is None:
                    recs.append({"num": item["num"], "passed": False, "detail": "未路由",
                                 "answer": "", "ms": 0})
                    continue
                res = run_intent(g["intent"], "w2_230", args.db_url)
                answer, ms_r = res["text"], 0
            else:
                hits = index.search(item["question"], args.topk)
                context = build_context(chunks, hits)
                ms_r = (time.perf_counter() - t1) * 1000
                answer, _usage = call_llm(item["question"], context, key)
            ms = (time.perf_counter() - t1) * 1000
            ok, detail = judge(answer, g["rule"], item["question"], "", "A")
            recs.append({"num": item["num"], "passed": ok, "detail": detail,
                         "answer": answer, "ms_retrieval": round(ms_r), "ms": round(ms)})
            print(f"  [{arm:6s}] {item['num']:2d} {'PASS' if ok else 'FAIL'} {detail[:40]}")
        passed = sum(r["passed"] for r in recs)
        report["arms"][arm] = {"passed": passed, "n": len(recs),
                               "seconds": round(time.perf_counter() - t0, 2),
                               "records": recs}
        print(f"[{arm}] {passed}/{len(recs)}  用时 {time.perf_counter() - t0:.1f}s")

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[saved]", args.out)


if __name__ == "__main__":
    main()
