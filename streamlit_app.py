# -*- coding: utf-8 -*-
"""RAG 岗位知识库 · 在线 Demo（Streamlit）

四个页签：问答 / 检索过程 / 查询日志 / 评测结果。
- 语料：data/corpus_all.json（W2 229 + BossHunter 1194，去重 1415 条）
- 检索：BM25 + bge-small-zh 向量 + RRF 2:1；向量不可用时自动降级为 BM25
- 统计类问题（多少条/占比/最高薪）走 SQL 字段索引，不走检索
- 每次问答都写 data/query_log.jsonl，第三个页签直接读这份日志
"""
import json
import os
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

os.environ.setdefault("RAG_CORPUS", str(DATA / ("corpus_all.json" if (DATA / "corpus_all.json").exists() else "corpus_230.json")))
os.environ.setdefault("RAG_VECTOR_CACHE", str(DATA / "vectors_all.npy"))
os.environ.setdefault("RAG_FAISS_INDEX", str(DATA / "faiss_all.index"))

st.set_page_config(page_title="岗位知识库问答 · Demo", page_icon="🔎", layout="wide")


class _VecShim:
    """向量不可用时的空实现，让 HybridRetriever 仍能只跑 BM25 那一路。"""

    def search(self, query, k, max_per_job=None):
        return []


CORPORA = {
    "w2_230": {"corpus": "corpus_230.json", "vectors": "vectors_230.npy", "index": "faiss_230.index",
               "label": "W2 229 条（原评测口径）"},
    "all": {"corpus": "corpus_all.json", "vectors": "vectors_all.npy", "index": "faiss_all.index",
            "label": "全量 1415 条（W2 + BossHunter）"},
}


@st.cache_resource(show_spinner="首次启动：切段 + 建索引（约 1 分钟）…")
def load_all(mode: str = "w2_230"):
    from ragjob import config as cfg
    from ragjob.bm25 import BM25Index
    from ragjob.corpus import build_chunks
    from ragjob.hybrid import HybridRetriever
    from ragjob.vector import VectorIndex

    spec = CORPORA[mode]
    # config 在 import 时就定了路径，这里直接改属性，切语料不用重启进程
    cfg.CORPUS = DATA / spec["corpus"]
    cfg.VECTOR_CACHE = DATA / spec["vectors"]
    cfg.FAISS_INDEX = DATA / spec["index"]

    chunks = build_chunks()
    bm25 = BM25Index(chunks)
    retrieval = "BM25 + 向量(bge-small-zh) + RRF"
    try:
        vec = VectorIndex(chunks, backend="faiss")
    except Exception as exc:  # 模型下不动/onnx 缺失时降级，不挡住页面
        vec = _VecShim()
        retrieval = f"BM25 单路（向量不可用：{type(exc).__name__}）"
    retriever = HybridRetriever(bm25, vec)
    return chunks, bm25, vec, retriever, retrieval


def api_key():
    try:
        if "DEEPSEEK_API_KEY" in st.secrets:
            return st.secrets["DEEPSEEK_API_KEY"]
    except Exception:
        pass
    return os.getenv("DEEPSEEK_API_KEY") or ""


mode = st.sidebar.radio("语料范围", list(CORPORA), format_func=lambda k: CORPORA[k]["label"], index=0)
st.sidebar.caption("229 条是原评测口径；全量含 BossHunter 1186 条真实 JD，干扰项更多，Recall 会下降 —— 两个数都要会解释。")


def hit_rows(chunks, hits):
    rows = []
    for rank, (score, idx) in enumerate(hits, 1):
        c = chunks[idx]
        rows.append({"#": rank, "分数": round(float(score), 4), "岗位": c.get("title", ""),
                     "公司": c.get("company", ""), "来源": c.get("src", ""), "段落": c.get("part", 0)})
    return rows


chunks, bm25, vec, retriever, retrieval = load_all(mode)
total_jobs = len({(c.get("title"), c.get("company")) for c in chunks})

st.title("岗位知识库问答 · RAG Demo")
st.caption(f"当前语料：{CORPORA[mode]['label']}　·　{total_jobs} 个岗位 / {len(chunks)} 个片段　·　{retrieval}　·　统计类问题走 SQL")

tab_ask, tab_trace, tab_log, tab_eval = st.tabs(["💬 问答", "🔍 检索过程", "🧾 查询日志", "📊 评测结果"])

with tab_ask:
    q = st.text_input("问点什么（岗位要求 / 技能分布 / 多少条这类统计）",
                      value="杭州 AI 应用岗一般要什么技能？")
    col1, col2, col3 = st.columns([1, 1, 3])
    use_llm = col1.checkbox("调用大模型生成答案", value=bool(api_key()), help="不勾就只返回检索到的片段")
    dataset = col2.selectbox("SQL 统计数据集", ["w2_230", "boss_1207"], index=0)
    if st.button("提问", type="primary") and q.strip():
        with st.spinner("检索中…"):
            from ragjob import qlog
            from ragjob.qa import answer

            t0 = time.perf_counter()
            try:
                res = answer(q, retriever, chunks, key=api_key() if use_llm else None, dataset=dataset)
            except Exception as exc:
                qlog.log_query(q, "error", dataset=dataset, elapsed_ms=(time.perf_counter() - t0) * 1000,
                               error=str(exc)[:200])
                st.error(f"出错了：{exc}")
                res = None
            else:
                if res["route"] == "sql" and not api_key():
                    pass
        if res:
            ms = (time.perf_counter() - t0) * 1000
            c1, c2, c3 = st.columns(3)
            c1.metric("路由", "SQL 统计" if res["route"] == "sql" else "RAG 检索")
            c2.metric("耗时", f"{ms:.0f} ms")
            c3.metric("召回片段", f"{len(res.get('hits') or [])} 段")
            if res["route"] == "sql":
                st.code(res.get("sql") or "", language="sql")
                st.success(res["answer"])
            else:
                if res["answer"]:
                    st.markdown(res["answer"])
                else:
                    st.info("未调用大模型：下面只展示检索到的片段")
                st.dataframe(hit_rows(chunks, res["hits"]), use_container_width=True, hide_index=True)
                for rank, (score, idx) in enumerate(res["hits"], 1):
                    c = chunks[idx]
                    with st.expander(f"[{rank}] {c.get('title','')} — {c.get('company','')}（分数 {score:.4f}）"):
                        st.write(c.get("text", ""))

with tab_trace:
    st.caption("同一句话，两路召回各自给了什么，再看 RRF 融合后的顺序 —— 面试常被问的就是这一步")
    qt = st.text_input("查询", value="向量检索 召回率 评测", key="trace_q")
    if st.button("看两路召回"):
        from ragjob.hybrid import rrf_fuse

        wide = 20
        b = bm25.search(qt, wide)
        v = vec.search(qt, wide) if not isinstance(vec, _VecShim) else []
        fused = rrf_fuse([b, v], weights=[2.0, 1.0], k=60, top_n=5, chunks=chunks)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader(f"BM25（{len(b)}）")
            st.dataframe(hit_rows(chunks, b[:8]), use_container_width=True, hide_index=True)
        with c2:
            st.subheader(f"向量（{len(v)}）")
            st.dataframe(hit_rows(chunks, v[:8]), use_container_width=True, hide_index=True)
        with c3:
            st.subheader("RRF 2:1 融合 top5")
            st.dataframe(hit_rows(chunks, fused), use_container_width=True, hide_index=True)

with tab_log:
    from ragjob import qlog

    if st.button("刷新"):
        st.rerun()
    rows = qlog.read_recent(200)
    if not rows:
        st.info("还没有查询记录：去「问答」问一句就会写进 data/query_log.jsonl")
    else:
        s = qlog.summary(200)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("最近查询", f"{s['n']} 次")
        m2.metric("P50 耗时", f"{s['p50_ms']} ms")
        m3.metric("P95 耗时", f"{s['p95_ms']} ms")
        m4.metric("报错次数", s["errors"])
        import pandas as pd
        st.dataframe(pd.DataFrame({"路由": list(s["routes"].keys()), "次数": list(s["routes"].values())}),
                     hide_index=True, use_container_width=False)
        st.dataframe(pd.DataFrame(rows)[["ts", "question", "route", "elapsed_ms", "n_hits", "error"]],
                     use_container_width=True, hide_index=True)
        with st.expander("日志原文（JSONL 一行一条）"):
            st.code("\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:10]), language="json")

with tab_eval:
    st.caption("仓库里已有的实测结果（不是现场跑出来的），字段名与 data/ 下的 json 一致")
    files = {
        "统计类：改 SQL 前": "eval_stats_before.json",
        "统计类：改 SQL 后": "eval_stats_mysql.json",
        "检索：numpy 后端": "recall_numpy.json",
        "检索：FAISS 后端": "recall_faiss.json",
        "端到端 20 题（LangChain）": "eval20q_lc_after.json",
    }
    cols = st.columns(len(files))
    for col, (label, name) in zip(cols, files.items()):
        p = DATA / name
        with col:
            st.markdown(f"**{label}**")
            if p.exists():
                obj = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    shown = {k: obj[k] for k in list(obj)[:6] if not isinstance(obj[k], (list, dict))}
                    st.json(shown or obj, expanded=False)
                else:
                    st.write(f"{len(obj)} 条记录")
            else:
                st.write("（缺文件）")
