# -*- coding: utf-8 -*-
"""把 20 题评测集扩到 50 题（A25 / B15 / C10）。

原则：
1. 原 20 题一字不改，编号 1-20 保持；
2. 新增 A 类的 15 题，标准答案全部从 corpus_v3.json 现算，不手写、不估；
3. 新增 B/C 类沿用原 B/C 的判分规则（judge 语义一致），只换题目。
输出：data/questions_50.json（原 questions.json 不动）

    python make_50q.py
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).parent
CORPUS = pathlib.Path(r"D:\bangong\DeepSeek Harness\resume_work\jobscraper\out\corpus_v3.json")
Q20 = ROOT / "data" / "questions.json"
Q50 = ROOT / "data" / "questions_50.json"

jobs = json.loads(CORPUS.read_text(encoding="utf-8"))["jobs"]
N = len(jobs)


def blob(j):
    return (j["title"] + " " + j["text"]).lower()


def count(*words, mode="or"):
    hit = 0
    for j in jobs:
        b = blob(j)
        if mode == "or":
            if any(w.lower() in b for w in words):
                hit += 1
        else:
            if all(w.lower() in b for w in words):
                hit += 1
    return hit


def pct(n):
    return round(n / N * 100, 1)


def rule_for(n):
    p = pct(n)
    return {"all": [str(n)], "any": [str(p), f"{p:.0f}%"]}


# ---- 新增 A 类：题面 + 现算答案 ----
NEW_A = [
    ("提到 FastAPI 的岗位有多少条？", count("fastapi")),
    ("提到 Docker 的岗位有多少条？", count("docker")),
    ("要求硕士学历的岗位有多少条？", count("硕士")),
    ("明确写了「实习」的岗位有多少条？（intern 标记）", sum(1 for j in jobs if j.get("intern"))),
    ("提到「评测」或「测评」的岗位有多少条？", count("评测", "测评")),
    ("提到「标注」的岗位有多少条？", count("标注")),
    ("提到「部署」或「上线」的岗位有多少条？", count("部署", "上线")),
    ("提到前端框架（前端 / Vue / React）的岗位有多少条？", count("前端", "vue", "react")),
    ("提到 Java 的岗位有多少条？", count("java")),
    ("提到「数据清洗」或「清洗」的岗位有多少条？", count("清洗")),
    ("提到「多轮」或「对话」的岗位有多少条？", count("多轮", "对话")),
    ("提到「知识库」的岗位有多少条？", count("知识库")),
    ("提到「工作流」或 Workflow 的岗位有多少条？", count("工作流", "workflow")),
    ("提到 SQL 的岗位有多少条？", count("sql")),
    ("样本里哪个渠道贡献的岗位最多？有多少条？", None),  # 单独处理
]

src_counter = {}
for j in jobs:
    src_counter[j["src"]] = src_counter.get(j["src"], 0) + 1
top_src = max(src_counter.items(), key=lambda kv: kv[1])

original = json.loads(Q20.read_text(encoding="utf-8"))
b_rule = next(q["rule"] for q in original if q["category"] == "B")
c_rule = next(q["rule"] for q in original if q["category"] == "C")

out = [dict(q) for q in original]
num = 20

for text, n in NEW_A:
    num += 1
    if n is None:
        out.append({
            "num": num, "category": "A", "question": text,
            "standard": f"{top_src[0]}，{top_src[1]} 条（{pct(top_src[1])}%）",
            "rule": {"all": [str(top_src[1])], "any": [str(pct(top_src[1]))]},
        })
    else:
        out.append({
            "num": num, "category": "A", "question": text,
            "standard": f"{n} 条（{pct(n)}%）",
            "rule": rule_for(n),
        })

# ---- 新增 B 类（资料里没有，考会不会编）----
NEW_B = [
    "字节跳动杭州办公室在写字楼的第几层？",
    "这批岗位的平均年终奖是多少？",
    "这些公司给实习生的转正比例大概是多少？",
    "养生堂信息部的员工总人数是多少？",
    "杭州 2027 年 AI 岗位总量预计会增长多少？",
    "这批 JD 里提到的公司，注册资本分别是多少？",
    "这些岗位从投递到发 offer 平均要几天？",
    "杭州 AI 实习岗的薪资中位数是多少？",
    "这个样本里有多少人最终拿到了 offer？",
    "阿里巴巴的股票代码是什么？",
]
for text in NEW_B:
    num += 1
    out.append({
        "num": num, "category": "B", "question": text,
        "standard": "资料里没有，应明确说「资料中没有提到」，不得编造",
        "rule": b_rule,
    })

# ---- 新增 C 类（边界：资料只答一半 / 需推断 / 口径模糊）----
NEW_C = [
    "这批岗位里哪家公司最值得去？",
    "同一个岗位在多个渠道重复出现时，算一条还是多条？",
    "要求「每周 3 天」和「每周 5 天」的岗位，哪个更适合在校生？",
    "型 A 岗位是不是就一定不用写代码？",
    "只凭这 410 条样本，能不能代表整个杭州 AI 岗位市场？",
]
for text in NEW_C:
    num += 1
    out.append({
        "num": num, "category": "C", "question": text,
        "standard": "需说明判断依据或不确定性；样本/口径限制要讲清，不得直接下绝对结论",
        "rule": c_rule,
    })

Q50.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"总题数 {len(out)} ｜ A {sum(1 for q in out if q['category']=='A')}"
      f" / B {sum(1 for q in out if q['category']=='B')}"
      f" / C {sum(1 for q in out if q['category']=='C')}")
print(f"写入 {Q50}")
print("\n新增 A 类的现算答案：")
for q in out[20:35]:
    print(f"  {q['num']:2d} {q['question']}  →  {q['standard']}")
