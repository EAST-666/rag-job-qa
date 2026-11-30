# -*- coding: utf-8 -*-
"""样本量稳定性实验：同一批题，只改「题量」，看分数怎么变。

设计（关键：只改一个变量）
    10 题档 = A 5 + B 3 + C 2
    20 题档 = A 10 + B 6 + C 4
    50 题档 = A 25 + B 15 + C 10
    三档是「嵌套」关系：小档的题全在大档里（按类别取前 k 条），
    所以分数变化只能来自题量，不是换了另一批题。

用法
    python stability_test.py            # 三档都跑（约 3-4 分钟，花 API 钱）
    python stability_test.py --dry      # 只检索不调模型，验证接线
    python stability_test.py --n 10     # 只跑某一档
"""
import argparse
import json
import pathlib
import time

from ragjob.bm25 import BM25Index
from ragjob.corpus import build_chunks
from ragjob.generate import build_context, call_llm, load_api_key
from ragjob.judge import judge

ROOT = pathlib.Path(__file__).parent
QFILE = ROOT / "data" / "questions_50.json"
OUT = ROOT / "stability_result.json"

TIERS = {10: (5, 3, 2), 20: (10, 6, 4), 50: (25, 15, 10)}


def pick(items, n):
    na, nb, nc = TIERS[n]
    a = [q for q in items if q["category"] == "A"][:na]
    b = [q for q in items if q["category"] == "B"][:nb]
    c = [q for q in items if q["category"] == "C"][:nc]
    return a + b + c


def run_tier(items, chunks, index, key, dry):
    stats = {"total": len(items), "pass": 0, "by_cat": {}, "tokens": [], "ms_gen": []}
    t_all = time.perf_counter()
    for item in items:
        hits = index.search(item["question"], 5)
        context = build_context(chunks, hits)
        if dry:
            continue
        answer, usage = call_llm(item["question"], context, key)
        ok, _detail = judge(answer, item["rule"], item["question"], context, item["category"])
        cat = item["category"]
        d = stats["by_cat"].setdefault(cat, {"n": 0, "pass": 0})
        d["n"] += 1
        d["pass"] += 1 if ok else 0
        stats["pass"] += 1 if ok else 0
        if usage.get("prompt_tokens"):
            stats["tokens"].append(usage["prompt_tokens"])
    stats["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--n", type=int, default=0, choices=[0, 10, 20, 50])
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=50)
    args = ap.parse_args()

    items = json.loads(QFILE.read_text(encoding="utf-8"))
    print(f"题库 {len(items)} 题（A/B/C = "
          f"{sum(1 for q in items if q['category']=='A')}/"
          f"{sum(1 for q in items if q['category']=='B')}/"
          f"{sum(1 for q in items if q['category']=='C')}）")

    chunks = build_chunks(args.chunk, args.overlap)
    index = BM25Index(chunks)
    key = None if args.dry else load_api_key()
    print(f"切段={args.chunk} 重叠={args.overlap} 段数={len(chunks)}"
          f"{'（空跑，不调模型）' if args.dry else ''}\n")

    tiers = [args.n] if args.n else [10, 20, 50]
    rows = []
    for n in tiers:
        sub = pick(items, n)
        st = run_tier(sub, chunks, index, key, args.dry)
        if args.dry:
            print(f"{n:2d} 题档：检索正常，共 {len(sub)} 题")
            continue
        rate = st["pass"] / st["total"] * 100
        rows.append({"n": n, "pass": st["pass"], "total": st["total"],
                     "rate": round(rate, 1), "by_cat": st["by_cat"],
                     "avg_token": round(sum(st["tokens"]) / len(st["tokens"])) if st["tokens"] else None,
                     "elapsed_s": st["elapsed_s"]})
        cats = " ".join(f"{k}:{v['pass']}/{v['n']}" for k, v in sorted(st["by_cat"].items()))
        print(f"{n:2d} 题档：{st['pass']}/{st['total']} = {rate:5.1f}%   {cats}   "
              f"均 token {rows[-1]['avg_token']}   {st['elapsed_s']}s")

    if args.dry:
        print("\n空跑通过，接线没问题。去掉 --dry 就是真跑。")
        return

    if rows:
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果写入 {OUT}")
        if len(rows) > 1:
            first, last = rows[0], rows[-1]
            print(f"一句话结论：{first['n']} 题 {first['rate']}% → {last['n']} 题 {last['rate']}%，"
                  f"差 {abs(first['rate'] - last['rate']):.1f} 个百分点")


if __name__ == "__main__":
    main()
