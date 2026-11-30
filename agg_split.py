# -*- coding: utf-8 -*-
"""把 A 类拆成「单段事实型」和「全量统计型」，分开看分数。

动机：50 题档 A 类只有 11/25，但把两类混在一起看，就说不清到底是
      「检索不行」还是「这类问题本来就不该用检索」。
用法：python agg_split.py
"""
import json
import pathlib

from ragjob.bm25 import BM25Index
from ragjob.corpus import build_chunks
from ragjob.generate import build_context, call_llm, load_api_key
from ragjob.judge import judge

ROOT = pathlib.Path(__file__).parent
Q = ROOT / "data" / "questions_50.json"

# 原 20 题里的 10 条 A 类是「单段可答」的事实/统计题；新增的 15 条是「全量聚合」题
FACT_MAX_NUM = 20

items = [q for q in json.loads(Q.read_text(encoding="utf-8")) if q["category"] == "A"]
chunks = build_chunks(300, 50)
index = BM25Index(chunks)
key = load_api_key()

buckets = {"fact": {"n": 0, "pass": 0, "rows": []}, "agg": {"n": 0, "pass": 0, "rows": []}}
for q in items:
    kind = "fact" if q["num"] <= FACT_MAX_NUM else "agg"
    hits = index.search(q["question"], 5)
    ctx = build_context(chunks, hits)
    ans, _u = call_llm(q["question"], ctx, key)
    ok, detail = judge(ans, q["rule"], q["question"], ctx, q["category"])
    b = buckets[kind]
    b["n"] += 1
    b["pass"] += 1 if ok else 0
    b["rows"].append({"num": q["num"], "ok": ok, "standard": q["standard"],
                      "answer": ans[:120], "detail": detail[:80]})
    print(f"{q['num']:2d} [{kind}] {'PASS' if ok else 'FAIL'}  {q['question'][:30]}")

print("\n=== 分组结果 ===")
for kind, b in buckets.items():
    name = "单段事实型" if kind == "fact" else "全量统计型"
    print(f"{name}：{b['pass']}/{b['n']} = {b['pass']/b['n']*100:.0f}%")

(ROOT / "agg_split.json").write_text(json.dumps(buckets, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
print("\n写入 agg_split.json")
