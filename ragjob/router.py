"""用大模型做一次「这个问题要不要走统计」的判断，正则兜底。"""
from __future__ import annotations

import json
import urllib.request
from typing import Optional

API_BASE = "https://api.deepseek.com/chat/completions"
PROMPT = (
    "判断用户这句话是想问「统计数字」（多少条、占比、排名、最高薪、哪个城市最多这类）"
    "还是想问「岗位要求/具体内容」。只回答一个词：STAT 或 RAG。\n\n用户："
)


def llm_says_stat(question: str, key: str, timeout: int = 8) -> Optional[bool]:
    if not key:
        return None
    body = json.dumps({
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": PROMPT + question[:200]}],
        "max_tokens": 4,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(
        API_BASE, data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = (data["choices"][0]["message"]["content"] or "").strip().upper()
    except Exception:
        return None
    if text.startswith("STAT"):
        return True
    if text.startswith("RAG"):
        return False
    return None
