# -*- coding: utf-8 -*-
"""查询日志：一行一个 JSON，追加写 data/query_log.jsonl。

为什么单独一个模块而不是 logging：
- 要能被网页直接读取（表格 / 最近查询 / 耗时分布），JSONL 最省事
- 要能审计（哪次走了 SQL、命中哪几段、耗时多少），字段固定比自由文本有用
"""
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = Path(os.getenv("RAG_QUERY_LOG", str(ROOT / "data" / "query_log.jsonl")))
MAX_BYTES = int(os.getenv("RAG_QUERY_LOG_MAX", str(5 * 1024 * 1024)))
TZ = timezone(timedelta(hours=8))


def _rotate() -> None:
    """超过 5MB 就改名留档，避免日志无限增长。"""
    try:
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > MAX_BYTES:
            bak = LOG_PATH.with_name(LOG_PATH.stem + datetime.now(TZ).strftime("_%Y%m%d_%H%M%S") + LOG_PATH.suffix)
            LOG_PATH.rename(bak)
    except OSError:
        pass


def log_query(question: str, route: str, dataset: str = "", elapsed_ms: float = 0.0,
              hits: Optional[List[Dict]] = None, sql: Optional[str] = None,
              intent: Optional[str] = None, cache_hit: bool = False,
              error: Optional[str] = None, answer_chars: int = 0,
              extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    _rotate()
    top = []
    for h in (hits or [])[:5]:
        top.append({"score": round(float(h.get("score", 0)), 4),
                    "title": h.get("title", ""),
                    "company": h.get("company", "")})
    rec = {
        "ts": datetime.now(TZ).isoformat(timespec="seconds"),
        "question": question,
        "route": route,
        "dataset": dataset,
        "elapsed_ms": round(float(elapsed_ms), 1),
        "n_hits": len(hits or []),
        "top": top,
        "sql": sql,
        "intent": intent,
        "cache_hit": bool(cache_hit),
        "answer_chars": answer_chars,
        "error": error,
    }
    if extra:
        rec.update(extra)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return rec


def read_recent(limit: int = 100) -> List[Dict[str, Any]]:
    """读最近 limit 条（倒序，最新在前）。"""
    if not LOG_PATH.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return list(reversed(rows))[:limit]


def summary(window: int = 200) -> Dict[str, Any]:
    rows = read_recent(window)
    if not rows:
        return {"n": 0, "routes": {}, "p50_ms": 0, "p95_ms": 0, "errors": 0}
    ms = sorted(float(r.get("elapsed_ms") or 0) for r in rows)
    routes: Dict[str, int] = {}
    for r in rows:
        routes[r.get("route", "?")] = routes.get(r.get("route", "?"), 0) + 1

    def pct(p: float) -> float:
        if not ms:
            return 0.0
        idx = min(len(ms) - 1, max(0, int(round(p * (len(ms) - 1)))))
        return round(ms[idx], 1)

    return {"n": len(rows), "routes": routes, "p50_ms": pct(0.5), "p95_ms": pct(0.95),
            "errors": sum(1 for r in rows if r.get("error"))}
