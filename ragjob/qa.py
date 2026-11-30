# -*- coding: utf-8 -*-
"""问答入口：先判断是不是统计/聚合类问题，是就走 SQL 聚合，否则走原来的 RAG。

统计类问题（多少条/占比/最高薪/哪个渠道最多…）用向量检索天然不合适：
答案是一行聚合数字，不在任何一条 JD 里。detect_intent 命中后直接查字段表，
把 SQL 和结果一起返回，便于审计；SQL 出错时回落到 RAG，不影响主流程。
"""
from typing import Any, Dict, List, Optional

from . import config
from .generate import build_context, call_llm
from .stats import detect_intent, run_intent


def answer(question: str, retriever, chunks: List[Dict], key: Optional[str] = None,
           stats_route: bool = True, dataset: str = "w2_230") -> Dict[str, Any]:
    if stats_route:
        intent = None
        try:
            intent = detect_intent(question)
        except Exception as exc:
            print(f"[qa] 统计意图识别失败，回落 RAG：{exc}")
        if intent:
            try:
                out = run_intent(intent, dataset)
                return {"route": "sql", "answer": out["text"], "intent": intent,
                        "sql": out.get("sql"), "hits": [], "usage": None}
            except Exception as exc:
                print(f"[qa] SQL 路由失败，回落 RAG：{exc}")

    hits = retriever.search(question, config.TOP_K)
    context = build_context(chunks, hits)
    if key is None:
        return {"route": "rag", "answer": "", "context": context, "hits": hits, "usage": None}
    text, usage = call_llm(question, context, key)
    return {"route": "rag", "answer": text, "context": context, "hits": hits, "usage": usage}
