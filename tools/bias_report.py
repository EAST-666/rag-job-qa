# -*- coding: utf-8 -*-
"""量化 230 条实存子集相对 410 条原始样本的分布偏差。

410 的分布只能从 `10_岗位画像统计汇总.txt` 读（原始语料已随 resume_work 删除），
所以只比它写了的四类口径：25 项技能、岗位类型、来源、学历「提及」。
注意：410 的学历是「按 JD 文本出现次数，一条可能多标」，230 也用同样口径。
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragjob.config import ROOT, STATS_DOC
from ragjob.skills import extract_skills

doc = STATS_DOC.read_text(encoding="utf-8")
n410 = 410

# 技能：取「- 名称：N 条（x%）」
skills_410 = {}
for name, n in re.findall(r"^- (.+?)：(\d+) 条（[\d.]+%）", doc, re.M):
    skills_410[name.strip()] = int(n)
# 来源分布
src_line = re.search(r"来源分布：(.+)", doc).group(1)
sources_410 = dict((m.group(1), int(m.group(2)))
                   for m in re.finditer(r"([^、\s]+) (\d+) 条", src_line))
# 类型
type_410 = {"A": 355, "B": 55}
edu_410 = {"硕士": 134, "本科": 244, "未写": 181}

rows = [json.loads(l) for l in (ROOT / "data" / "jds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
n230 = len(rows)

skill_cnt = Counter()
for r in rows:
    for s in set(extract_skills(r["text"])):
        skill_cnt[s] += 1

edu_cnt = {
    "硕士": sum("硕士" in r["text"] for r in rows),
    "本科": sum("本科" in r["text"] for r in rows),
    "未写": sum((r.get("education") in (None, "", "未写")) for r in rows),
}
type_cnt = Counter(r["job_type"] for r in rows)
src_cnt = Counter(r["source"] for r in rows)

skills_cmp = []
for name, c410 in skills_410.items():
    c230 = skill_cnt.get(name, 0)
    skills_cmp.append({"skill": name, "n410": c410, "pct410": round(c410 / n410 * 100, 1),
                       "n230": c230, "pct230": round(c230 / n230 * 100, 1),
                       "delta_pp": round(c230 / n230 * 100 - c410 / n410 * 100, 1)})

out = {
    "n410": n410, "n230": n230,
    "skills": skills_cmp,
    "type": [{"key": k, "pct410": round(v / n410 * 100, 1),
              "pct230": round(type_cnt.get(k, 0) / n230 * 100, 1)}
             for k, v in type_410.items()],
    "source": [{"key": k, "n410": v, "pct410": round(v / n410 * 100, 1),
                "n230": src_cnt.get(k, 0), "pct230": round(src_cnt.get(k, 0) / n230 * 100, 1)}
               for k, v in sources_410.items()],
    "education_mentions": [{"key": k, "pct410": round(v / n410 * 100, 1),
                            "pct230": round(edu_cnt[k] / n230 * 100, 1)}
                           for k, v in edu_410.items()],
    "note": "410 的学历按出现次数统计；230 同口径（文本是否出现），未写=结构化字段为空",
}
(ROOT / "data" / "bias_230_vs_410.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"n410={n410} n230={n230}")
print(f"{'口径':<22}{'410':>8}{'230':>8}{'差(pp)':>9}")
for k, v in type_410.items():
    p230 = type_cnt.get(k, 0) / n230 * 100
    print(f"{'类型'+k:<22}{v/n410*100:>8.1f}{p230:>8.1f}{p230-v/n410*100:>9.1f}")
for k, v in sources_410.items():
    p230 = src_cnt.get(k, 0) / n230 * 100
    print(f"{'来源:'+k:<22}{v/n410*100:>8.1f}{p230:>8.1f}{p230-v/n410*100:>9.1f}")
for k, v in edu_410.items():
    p230 = edu_cnt[k] / n230 * 100
    print(f"{'学历:'+k:<22}{v/n410*100:>8.1f}{p230:>8.1f}{p230-v/n410*100:>9.1f}")
print("\n技能 Top10 偏差：")
for s in skills_cmp[:10]:
    print(f"{s['skill']:<22}{s['pct410']:>7.1f}{s['pct230']:>8.1f}{s['delta_pp']:>9.1f}")
