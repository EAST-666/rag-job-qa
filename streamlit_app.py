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
import re
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

os.environ.setdefault("RAG_CORPUS", str(DATA / ("corpus_all.json" if (DATA / "corpus_all.json").exists() else "corpus_230.json")))
os.environ.setdefault("RAG_VECTOR_CACHE", str(DATA / "vectors_all.npy"))
os.environ.setdefault("RAG_FAISS_INDEX", str(DATA / "faiss_all.index"))

BUILD_TAG = "2026-11-30-t6"
st.set_page_config(page_title="岗位知识库问答 · 在线 Demo", page_icon="🔎", layout="wide")

# 隐藏 Streamlit 自带的英文按钮（表格工具条、输入框英文提示），页面上只留中文
st.markdown(
    """
    <style>
    [data-testid="stElementToolbar"] {display: none !important;}   /* 表格右上角 Show/hide columns 等 */
    [data-testid="InputInstructions"] {display: none !important;}  /* 输入框下 "Press Enter to apply" */
    [data-testid="stToolbar"] {visibility: hidden !important;}     /* 右上角 Deploy / 三点菜单 */
    [data-testid="stHeader"] [data-testid="stBaseButton-header"] {display: none !important;}  /* 顶部 Deploy 按钮 */
    </style>
    """,
    unsafe_allow_html=True,
)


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
DATASETS = {"w2_230": "W2 语料（229 条）", "boss_1207": "BOSS 库（1207 条）"}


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
    retrieval = "BM25 + 向量(bge-small-zh) + RRF 融合"
    try:
        vec = VectorIndex(chunks, backend="faiss")
    except Exception as exc:  # 模型下不动/onnx 缺失时降级，不挡住页面
        vec = _VecShim()
        retrieval = f"仅 BM25（向量不可用：{type(exc).__name__}）"
    retriever = HybridRetriever(bm25, vec)
    return chunks, bm25, vec, retriever, retrieval


LLM_QUOTA = 10  # 每个浏览器会话最多调用大模型 10 次，防止额度被刷


def api_key():
    """服务端密钥：优先 Streamlit Secrets，其次环境变量。永远不回传到前端。"""
    v = None
    try:
        v = st.secrets.get("DEEPSEEK_API_KEY")
    except Exception:
        try:
            v = st.secrets["DEEPSEEK_API_KEY"]
        except Exception:
            v = None
    return (v or os.getenv("DEEPSEEK_API_KEY") or "").strip()


def llm_quota_left() -> int:
    return max(0, LLM_QUOTA - int(st.session_state.get("llm_used", 0)))


def llm_quota_spend() -> None:
    st.session_state["llm_used"] = int(st.session_state.get("llm_used", 0)) + 1


def hit_rows(chunks, hits):
    rows = []
    for rank, (score, idx) in enumerate(hits, 1):
        c = chunks[idx]
        rows.append({"名次": rank, "相似度": round(float(score), 4), "岗位": c.get("title", ""),
                     "公司": c.get("company", ""), "来源": c.get("src", ""), "第几段": c.get("part", 0)})
    return rows


with st.sidebar:
    st.subheader("语料范围")
    mode = st.radio(
        "语料范围",
        list(CORPORA),
        format_func=lambda k: CORPORA[k]["label"],
        index=0,
        label_visibility="collapsed",
        help="229 条是写评测报告时的口径；全量把 BOSS 库也并进来，干扰项多，指标会下降。",
    )
    st.caption("229 条 = 原评测口径；全量 = 229 + BOSS 库 1186 条真实 JD。干扰项变多，Recall 会下降，两个数都留着。")
    st.caption(f"构建 {BUILD_TAG}")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**石东霆 · 求职作品 Demo**")
    st.sidebar.markdown("📮 sdt3080@foxmail.com")
    st.sidebar.markdown("[GitHub · EAST-666](https://github.com/EAST-666)")
    with st.expander("这个 demo 在做什么"):
        st.markdown(
            "- 检索：BM25 + 向量（bge-small-zh）+ RRF 2:1 融合\n"
            "- 统计类问题（多少条、占比、最高薪）走 SQL，不走检索\n"
            "- 每次问答写一行日志到 `data/query_log.jsonl`\n"
            "- 代码：[rag-job-qa](https://github.com/EAST-666/rag-job-qa)"
        )

chunks, bm25, vec, retriever, retrieval = load_all(mode)
total_jobs = len({(c.get("title"), c.get("company")) for c in chunks})

st.title("岗位知识库问答 · 在线 Demo")
st.caption("首次打开需要 30–60 秒预热（免费实例会休眠），之后就快；下面的示例问题点一下就能跑。")
st.caption(
    f"当前语料：{CORPORA[mode]['label']}　·　{total_jobs} 个岗位 / {len(chunks)} 个片段"
    f"　·　{retrieval}　·　统计类问题走 SQL"
)

tab_ask, tab_trace, tab_log, tab_eval = st.tabs(["💬 问答", "🔍 检索过程", "🧾 查询日志", "📊 评测结果"])

with tab_ask:
    EXAMPLES = [
        "杭州 AI 应用岗一般要什么技能？",
        "AI Agent 岗位最常要求哪些技术栈",
        "提到 Python 的岗位有多少条？",
    ]
    if "q_val" not in st.session_state:
        st.session_state["q_val"] = EXAMPLES[0]
    ex_cols = st.columns(len(EXAMPLES))
    for i, ex in enumerate(EXAMPLES):
        if ex_cols[i].button(f"示例 {i + 1}", key=f"ex{i}", help=ex):
            st.session_state["q_val"] = ex
            st.session_state["ask_now"] = True
    q = st.text_input(
        "问点什么（岗位要求 / 技能分布 / 多少条这类统计）",
        key="q_val",
        help="问要求类问题走检索；问“多少条 / 占比 / 最高薪”会自动路由到 SQL 统计。",
    )
    col1, col2 = st.columns([1, 1])
    use_llm = col1.checkbox(
        "调用大模型生成答案",
        value=bool(api_key()),
        help=f"勾选后由服务端调用大模型，把检索到的片段写成一段中文回答（不需要你填 key；本会话还剩 {llm_quota_left()} 次）。",
    )
    dataset = col2.selectbox(
        "SQL 统计用的数据集",
        list(DATASETS),
        format_func=lambda k: DATASETS[k],
        index=0,
        help="统计类问题在哪个数据集上算：W2 是评测集，BOSS 库是真实投递岗位。",
    )
    ask = st.button("提问", type="primary", help="按回车也行；结果会写进查询日志。")
    if st.session_state.pop("ask_now", False):
        ask = True
    if ask and q.strip():
        from ragjob import qlog
        from ragjob.qa import answer

        key = api_key()
        want_llm = bool(use_llm)
        if want_llm and not key:
            st.info("大模型作答未启用（服务端没有注入密钥），下面展示的是检索结果。")
            want_llm = False
        if want_llm and llm_quota_left() <= 0:
            st.info(f"本会话的大模型作答次数已用完（{LLM_QUOTA} 次），下面展示的仍是检索结果。")
            want_llm = False

        with st.spinner("检索中…"):
            t0 = time.perf_counter()
            try:
                res = answer(q, retriever, chunks, key=key if want_llm else None, dataset=dataset,
                             router_key=key)
            except Exception as exc:
                msg = str(exc)
                if want_llm and ("401" in msg or "Unauthorized" in msg):
                    st.warning("大模型作答暂不可用（密钥未生效），下面是检索结果，功能不受影响。")
                    want_llm = False
                    try:
                        res = answer(q, retriever, chunks, key=None, dataset=dataset, router_key=key)
                    except Exception as exc2:
                        qlog.log_query(q, "error", dataset=dataset,
                                       elapsed_ms=(time.perf_counter() - t0) * 1000,
                                       error=str(exc2)[:200])
                        st.error("检索也出错了，请稍后再试。")
                        res = None
                else:
                    qlog.log_query(q, "error", dataset=dataset,
                                   elapsed_ms=(time.perf_counter() - t0) * 1000,
                                   error=msg[:200])
                    st.error(f"出错了：{msg[:160]}")
                    res = None
            if want_llm and res:
                llm_quota_spend()
        if res:
            ms = (time.perf_counter() - t0) * 1000
            c1, c2, c3 = st.columns(3)
            c1.metric("走了哪条路", "SQL 统计" if res["route"] == "sql" else "RAG 检索", help="统计类问题走 SQL，其余走向量+BM25 检索。")
            c2.metric("耗时", f"{ms:.0f} ms", help="从收到问题到出结果的时间。")
            if res["route"] == "sql":
                m = re.search(r"(\d+)\s*条", res.get("answer") or "")
                shown = (m.group(1) + " 条") if m else f"{len(res.get('rows') or [])} 行"
                c3.metric("命中岗位", shown, help="统计口径命中的岗位数（不是召回片段）。")
            else:
                c3.metric("召回片段", f"{len(res.get('hits') or [])} 段", help="检索路径下取回的上下文片段数。")
            if res["route"] == "sql":
                st.code(res.get("sql") or "", language="sql")
                st.success(res["answer"])
            else:
                if res["answer"]:
                    st.markdown(res["answer"])
                else:
                    st.info("没有调用大模型：下面只展示检索到的片段")
                st.dataframe(hit_rows(chunks, res["hits"]), use_container_width=True, hide_index=True)
                st.caption("点开任一条可以看原文；片段按相似度从高到低排。")
                for rank, (score, idx) in enumerate(res["hits"], 1):
                    c = chunks[idx]
                    with st.expander(f"第 {rank} 条 · {c.get('title','')} — {c.get('company','')}（相似度 {score:.4f}）"):
                        st.write(c.get("text", ""))

with tab_trace:
    st.caption("同一句话，两路召回各自给了什么，再看 RRF 融合后的顺序 —— 面试常被问的就是这一步。")
    qt = st.text_input("输入一句话，看两路召回", value="向量检索 召回率 评测", key="trace_q",
                       help="这里只做检索、不调大模型，用来解释“为什么要融合”。")
    if st.button("看两路召回", help="同时跑 BM25 与向量检索，再按 RRF 2:1 融合。"):
        from ragjob.hybrid import rrf_fuse

        wide = 20
        b = bm25.search(qt, wide)
        v = vec.search(qt, wide) if not isinstance(vec, _VecShim) else []
        fused = rrf_fuse([b, v], weights=[2.0, 1.0], k=60, top_n=5, chunks=chunks)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader(f"BM25 命中 {len(b)} 条")
            st.dataframe(hit_rows(chunks, b[:8]), use_container_width=True, hide_index=True)
        with c2:
            st.subheader(f"向量命中 {len(v)} 条")
            st.dataframe(hit_rows(chunks, v[:8]), use_container_width=True, hide_index=True)
        with c3:
            st.subheader("融合后前 5 条")
            st.dataframe(hit_rows(chunks, fused), use_container_width=True, hide_index=True)

with tab_log:
    from ragjob import qlog

    if st.button("刷新日志", help="重新读一遍 data/query_log.jsonl。"):
        st.rerun()
    rows = qlog.read_recent(200)
    if not rows:
        st.info("还没有查询记录：去「问答」问一句，就会自动写进日志。")
    else:
        s = qlog.summary(200)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("最近查询", f"{s['n']} 次", help="最近 200 条记录里有效查询的条数。")
        m2.metric("P50 耗时", f"{s['p50_ms']} ms", help="一半请求比这个快。")
        m3.metric("P95 耗时", f"{s['p95_ms']} ms", help="95% 的请求比这个快，用来看长尾。")
        m4.metric("报错次数", s["errors"], help="检索或调用大模型抛异常的次数。")
        import pandas as pd
        st.markdown("**按路由统计**")
        st.dataframe(pd.DataFrame({"路由": list(s["routes"].keys()), "次数": list(s["routes"].values())}),
                     hide_index=True, use_container_width=False)
        st.markdown("**最近的问题**")
        st.dataframe(pd.DataFrame(rows)[["ts", "question", "route", "elapsed_ms", "n_hits", "error"]],
                     use_container_width=True, hide_index=True)
        with st.expander("日志原文（一行一条 JSON）"):
            st.code("\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:10]))

with tab_eval:
    st.caption("仓库里已有的实测结果（不是在页面上现跑的），字段名与 data/ 下的 json 文件一致。")
    files = {
        "统计类：改 SQL 之前": "eval_stats_before.json",
        "统计类：改 SQL 之后": "eval_stats_mysql.json",
        "检索：numpy 后端": "recall_numpy.json",
        "检索：FAISS 后端": "recall_faiss.json",
        "端到端 20 题": "eval20q_lc_after.json",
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
    st.caption("扩大语料后的召回对比见 README「全量语料与两套召回数字」：229 条 1.00/0.82 → 全量 0.90/0.80（关键词型）。")
