# -*- coding: utf-8 -*-
"""把 data/jds.jsonl（W2 230）与 data/jds_boss.jsonl（BOSS 1205）导入 SQL 层。

用法：
    python tools/import_jds.py                       # 两个数据集都导
    python tools/import_jds.py --only w2_230         # 只导主评测语料
    python tools/import_jds.py --replace             # 先删同 dataset 旧数据（默认就是 replace）
    python tools/import_jds.py --db-url mysql+pymysql://...
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragjob import config  # noqa: E402
from ragjob.db import Job, JobSkill, init_db, session_scope, table_counts  # noqa: E402

DEFAULT_FILES = [ROOT / "data" / "jds.jsonl", ROOT / "data" / "jds_boss.jsonl"]


def import_file(path: Path, url: str = None, dataset: str = None):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return 0
    ds = dataset or rows[0].get("dataset") or path.stem
    t0 = time.perf_counter()
    with session_scope(url) as s:
        s.query(Job).filter(Job.dataset == ds).delete(synchronize_session=False)
        s.flush()
        for r in rows:
            job = Job(
                dataset=ds,
                source_file=r.get("source_file", "")[:255],
                title=(r.get("title") or "")[:255],
                company=(r.get("company") or "")[:255],
                source=(r.get("source") or "")[:32],
                job_type=(r.get("job_type") or "")[:1],
                is_intern=bool(r.get("is_intern")),
                city=(r.get("city") or "")[:32],
                district=(r.get("district") or "")[:64],
                salary_text=(r.get("salary_text") or "")[:64],
                salary_min=r.get("salary_min"),
                salary_max=r.get("salary_max"),
                salary_unit=(r.get("salary_unit") or "万/月")[:16],
                education=(r.get("education") or "")[:16],
                experience_min=r.get("experience_min"),
                experience_max=r.get("experience_max"),
                experience_text=(r.get("experience_text") or "")[:64],
                text=r.get("text") or "",
                raw_len=int(r.get("raw_len") or len(r.get("text") or "")),
            )
            s.add(job)
            s.flush()  # 拿到自增 id；1205 条 sqlite 下约 1 秒
            for sk in r.get("skills") or []:
                s.add(JobSkill(job_id=job.id, dataset=ds, skill=sk[:64]))
    print(f"[ok] {path.name}: dataset={ds} rows={len(rows)} "
          f"elapsed={time.perf_counter() - t0:.2f}s")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=[str(p) for p in DEFAULT_FILES])
    ap.add_argument("--db-url", default=None)
    ap.add_argument("--dataset", default=None, help="覆盖 jsonl 里的 dataset 名")
    ap.add_argument("--only", default=None, help="只导某个 dataset（按 jsonl 里的 dataset 字段判断）")
    args = ap.parse_args()
    init_db(args.db_url)
    total = 0
    for f in args.files:
        p = Path(f)
        if not p.exists():
            print(f"[skip] not found: {p}")
            continue
        if args.only:
            first = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
            if (args.dataset or first.get("dataset")) != args.only:
                continue
        total += import_file(p, args.db_url, args.dataset)
    print("[done]", table_counts(args.db_url), "imported", total)
    print("[db]", args.db_url or config.DATABASE_URL)


if __name__ == "__main__":
    main()
