# -*- coding: utf-8 -*-
"""Redis 缓存：问题向量 + 问答对，Redis 不可用时自动降级到进程内字典。

key 统一为 sha256(作用域 + 问题 + topk) 的前 24 位：
- vec:<hash>   单条问题的 512 维归一化向量（JSON list）
- qa:<hash>    完整问答记录（检索 hits + 上下文 + 答案 + usage + 耗时）
TTL 默认 config.CACHE_TTL（3600s），降级字典同样按时间戳过期，避免内存无限涨。

为什么不用 redis-py 的连接池做重试：主流程不能被缓存拖死，连接超时 0.2s、
读超时 0.3s，任何异常都吞掉并标记 degraded，只打一次日志。
"""
import hashlib
import json
import threading
import time
from typing import Any, Dict, Optional

from . import config

_lock = threading.Lock()
_mem: Dict[str, tuple] = {}
_client = None
_state = {"tried": False, "ok": False, "degraded": False, "hits": 0, "misses": 0}


def _connect():
    global _client
    if _state["tried"]:
        return _client
    _state["tried"] = True
    try:
        import redis
        _client = redis.Redis.from_url(config.REDIS_URL, socket_connect_timeout=0.2,
                                       socket_timeout=0.3, decode_responses=True)
        _client.ping()
        _state["ok"] = True
    except Exception as exc:  # 连不上就静默降级
        _client = None
        _state["degraded"] = True
        print(f"[cache] Redis 不可用，降级为内存字典：{type(exc).__name__}: {exc}")
    return _client


def make_key(scope: str, question: str, topk: int = 0) -> str:
    raw = f"{scope}|{question}|{topk}".encode("utf-8")
    return f"{scope}:{hashlib.sha256(raw).hexdigest()[:24]}"


def get(key: str) -> Optional[Any]:
    client = _connect()
    if client is not None:
        try:
            raw = client.get(key)
            _state["hits" if raw is not None else "misses"] += 1
            return json.loads(raw) if raw is not None else None
        except Exception:
            pass
    now = time.time()
    with _lock:
        item = _mem.get(key)
        if item and item[1] > now:
            _state["hits"] += 1
            return item[0]
        if item:
            _mem.pop(key, None)
        _state["misses"] += 1
    return None


def set(key: str, value: Any, ttl: int = None) -> None:
    ttl = config.CACHE_TTL if ttl is None else ttl
    client = _connect()
    if client is not None:
        try:
            client.setex(key, ttl, json.dumps(value, ensure_ascii=False))
            return
        except Exception:
            pass
    with _lock:
        _mem[key] = (value, time.time() + ttl)
        if len(_mem) > 5000:  # 粗粒度防爆
            for k in list(_mem)[:1000]:
                _mem.pop(k, None)


def stats() -> Dict[str, Any]:
    total = _state["hits"] + _state["misses"]
    return {"backend": "redis" if _state["ok"] else "memory",
            "degraded": _state["degraded"], "hits": _state["hits"],
            "misses": _state["misses"],
            "hit_rate": round(_state["hits"] / total, 3) if total else 0.0}


def reset_stats() -> None:
    _state["hits"] = 0
    _state["misses"] = 0
