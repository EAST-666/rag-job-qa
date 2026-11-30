# -*- coding: utf-8 -*-
"""建表脚本：python tools/init_db.py [--drop] [--db-url ...]

默认读 DATABASE_URL，没设则用 sqlite:///data/job_qa.db。
切 MySQL 示例：
    set DATABASE_URL=mysql+pymysql://user:pass@127.0.0.1:3306/job_qa?charset=utf8mb4
    python tools/init_db.py --drop
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragjob import config  # noqa: E402
from ragjob.db import init_db, table_counts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-url", default=None)
    ap.add_argument("--drop", action="store_true", help="先删表再建（会清空数据）")
    args = ap.parse_args()
    url = args.db_url or config.DATABASE_URL
    engine = init_db(url, drop=args.drop)
    print(f"[ok] created tables on {engine.url}")
    print("[counts]", table_counts(url))


if __name__ == "__main__":
    main()
