# -*- coding: utf-8 -*-
"""把两份 JD jsonl（W2 230 + BossHunter 1205）合并成 corpus_all.json，供检索用。"""
import argparse
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(p, dataset=None, src_default=""):
    rows = []
    with io.open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if dataset and r.get("dataset") and r["dataset"] != dataset:
                continue
            text = (r.get("text") or r.get("jd") or "").strip()
            if len(text) < 80:
                continue
            rows.append({"title": r.get("title") or "", "company": r.get("company") or "",
                         "src": r.get("source") or src_default, "text": text,
                         "city": r.get("city") or "", "salary_text": r.get("salary_text") or "",
                         "dataset": r.get("dataset") or ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2", default=str(ROOT / "data" / "jds.jsonl"))
    ap.add_argument("--boss", default=str(ROOT / "data" / "jds_boss.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "corpus_all.json"))
    ap.add_argument("--meta-out", default=str(ROOT / "data" / "build_meta_all.json"))
    args = ap.parse_args()

    w2 = load_jsonl(args.w2, src_default="51job")
    boss = load_jsonl(args.boss, src_default="BOSS直聘")
    # 去掉完全重复（标题+公司+正文前 80 字）
    seen, jobs = set(), []
    for r in w2 + boss:
        key = (r["title"], r["company"], r["text"][:80])
        if key in seen:
            continue
        seen.add(key)
        jobs.append(r)
    Path(args.out).write_text(json.dumps({"jobs": jobs}, ensure_ascii=False), encoding="utf-8")
    meta = {"total": len(jobs), "w2": len(w2), "boss": len(boss),
            "by_src": {}, "avg_len": round(sum(len(j["text"]) for j in jobs) / max(1, len(jobs)), 1)}
    for j in jobs:
        meta["by_src"][j["src"]] = meta["by_src"].get(j["src"], 0) + 1
    Path(args.meta_out).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
