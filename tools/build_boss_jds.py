# -*- coding: utf-8 -*-
"""把 BossHunter 抓取的 BOSS 直聘 JD（sqlite）导成 jds_boss.jsonl。

只用于 SQL 统计层的大样本演示，口径与 230 条 W2 子集严格分开：
- dataset = boss_1207（去重后实际条数见 build_meta_boss.json）
- 无 job_type（BOSS 不标 A/B），无 district
- experience/education 两列混入了「5天/周」「3个月」这类实习周期，凡是识别不出的
  一律记「未写/NULL」，不猜
用法：python tools/build_boss_jds.py
"""
import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ragjob.skills import extract_skills  # noqa: E402
from build_jds import parse_city, parse_education, parse_experience, parse_salary  # noqa: E402

DEFAULT_DB = Path(r"D:\bangong\BossHunter\data\bosshunter.db")
EXP_OK = re.compile(r"^(经验不限|在校/应届|无需经验|\d+年以内|\d+-\d+年|\d+年以上)$")


def clean_jd(text: str) -> str:
    text = (text or "").replace("\ufeff", "").replace("\u200b", "")
    text = re.sub(r"(?i)kanzhun", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build(db: Path, limit: int = 0):
    t0 = time.perf_counter()
    con = sqlite3.connect(str(db))
    con.row_factory = sqlite3.Row
    sql = ("SELECT id, title, company, salary, city, experience, education, recruitment_type, jd "
           "FROM jobs WHERE (deleted_at IS NULL) AND jd IS NOT NULL AND length(trim(jd)) > 0 "
           "ORDER BY id")
    rows = con.execute(sql).fetchall()
    con.close()
    if limit:
        rows = rows[:limit]

    out, dropped = [], 0
    for r in rows:
        title = (r["title"] or "").strip()
        body = clean_jd(r["jd"])
        if not title or len(body) < 20:
            dropped += 1
            continue
        company = (r["company"] or "").strip() or "未标注"
        city, district = parse_city(r["city"] or "")
        lo, hi, salary_raw = parse_salary(r["salary"] or "")
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        exp_raw = (r["experience"] or "").strip()
        if EXP_OK.match(exp_raw):
            exp_min, exp_max, _ = parse_experience(exp_raw)
        else:
            exp_min, exp_max = None, None
        edu = parse_education(r["education"] or "")
        rec = (r["recruitment_type"] or "").strip()
        is_intern = rec in ("campus", "intern") or bool(re.search(r"实习", title))
        out.append({
            "dataset": "boss_1207",
            "source_file": str(db),
            "title": title,
            "company": company,
            "source": "BOSS直聘",
            "job_type": "",
            "is_intern": is_intern,
            "city": city or (r["city"] or "").strip() or "未标注",
            "district": district,
            "salary_text": salary_raw or (r["salary"] or "").strip(),
            "salary_min": round(lo, 3) if lo is not None else None,
            "salary_max": round(hi, 3) if hi is not None else None,
            "salary_unit": "万/月",
            "education": edu or "未写",
            "experience_min": exp_min,
            "experience_max": exp_max,
            "experience_text": exp_raw if exp_min is None and exp_max is None else exp_raw,
            "skills": extract_skills(" ".join([title, company, body])),
            "text": body,
            "raw_len": len(body),
        })
    meta = {
        "db": str(db),
        "raw_rows": len(rows),
        "kept": len(out),
        "dropped_short": dropped,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "note": ("BOSS 直聘抓取样本，仅用于 SQL 大样本演示；experience/education 列混有"
                 "「5天/周」「3个月」等实习周期，识别不出的记 NULL/未写"),
    }
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(ROOT / "data" / "jds_boss.jsonl"))
    ap.add_argument("--meta-out", default=str(ROOT / "data" / "build_meta_boss.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows, meta = build(Path(args.db), args.limit)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(args.meta_out).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
