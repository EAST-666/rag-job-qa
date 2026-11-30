# -*- coding: utf-8 -*-
"""全局配置：路径、模型、默认参数。

所有相对路径都以仓库根目录为基准，换机器只需改 CORPUS / STATS_DOC 两处
（或用环境变量 RAG_CORPUS / RAG_STATS_DOC / RAG_API_KEY 覆盖）。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------- 数据 ----------
# 原 410 条语料 corpus_v3.json 随 DSH 安装目录更新被删除（全盘不可恢复）。
# W2 汇编里实存 230 条，已由 tools/build_jds.py 重建为 data/corpus_230.json。
# 默认指向重建语料；要切回外部语料时用 RAG_CORPUS 覆盖。
_LEGACY_CORPUS = Path(r"D:\bangong\DeepSeek Harness\resume_work\jobscraper\out\corpus_v3.json")
_REBUILT_CORPUS = ROOT / "data" / "corpus_230.json"
CORPUS = Path(os.getenv("RAG_CORPUS", str(_LEGACY_CORPUS if _LEGACY_CORPUS.exists() else _REBUILT_CORPUS)))
# W2 与仓库同级；2026-11-30 目录从「求职」整体搬到「job-hunting」，这里按相对位置找，不写死盘符
_W2 = ROOT.parent / "W2" / "01_知识库文档"
_REPO_STATS = ROOT / "data" / "stats_230.txt"
_DEFAULT_STATS = _REPO_STATS if _REPO_STATS.exists() else _W2 / "10_岗位画像统计汇总.txt"
STATS_DOC = Path(os.getenv("RAG_STATS_DOC", str(_DEFAULT_STATS)))
QUESTIONS = ROOT / "data" / "questions.json"
KEY_FILE = Path(os.getenv("RAG_API_KEY_FILE", ROOT / "key.txt"))

# 向量缓存：旧 vectors_bge_small_zh.npy 是 410 条切出的 1820 段，段数对不上不能复用
VECTOR_CACHE = Path(os.getenv("RAG_VECTOR_CACHE", ROOT / "data" / "vectors_230.npy"))
FAISS_INDEX = Path(os.getenv("RAG_FAISS_INDEX", ROOT / "data" / "faiss_230.index"))
# numpy = 原手写余弦；faiss = IndexFlatIP（归一化后内积=余弦）
VECTOR_BACKEND = os.getenv("RAG_VECTOR_BACKEND", "numpy")

# ---------- SQL 字段索引层 ----------
# 默认 sqlite，切 MySQL 时只改这一个环境变量（如 mysql+pymysql://user:pass@host/db?charset=utf8mb4）
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(ROOT / 'data' / 'job_qa.db').as_posix()}")

# ---------- Redis 缓存 ----------
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
CACHE_TTL = int(os.getenv("RAG_CACHE_TTL", "3600"))

# ---------- 模型 ----------
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
TEMPERATURE = 0.3
MAX_TOKENS = 480   # demo 用途：够回答一段，省额度

# ---------- 检索默认参数 ----------
CHUNK_SIZE = 300      # 切段长度，0 = 不切
CHUNK_OVERLAP = 50    # 相邻段重叠字数
TOP_K = 5             # 每次召回段数
MAX_PER_JOB = 1       # 同一岗位最多占几个召回名额
MIN_DOC_LEN = 80      # 正文短于此的文档直接丢弃

SYSTEM_PROMPT = """# 角色
你是求职资料助手，服务对象是一个计算机专业应届生，正在找杭州的 AI 实习。
你的知识只来自下面提供的「资料」，资料是真实岗位 JD 的片段。

# 资料
{knowledge}

# 任务
根据资料回答用户的问题。答案要具体，能直接拿去用。

# 规则
1. 资料里没有的内容，直接回答「资料中没有提到这个，我不能确定」，不要用常识补。
2. 每个结论后面用 【来源：第N段】 标出依据；没有依据的句子不要写。
3. 涉及数字（条数、比例）必须照资料里写，不要估算。
4. 回答控制在 300 字以内，用短句，不要客套话。
5. 不要输出代码，不要输出 JSON。
6. 不要用 markdown 加粗（不要出现 ** 号）。

# 输出格式
直接给答案，不要复述问题。"""

# 疑问词、虚词：查询里出现也当没出现
STOP_TERMS = set("哪类哪些什么怎么为什么如何可以吗呢的是了在有和与及或更强调要求岗位")

# 统计型问题（多少条 / 占比 / 频率）要优先给统计汇总加权
AGGREGATE_ROUTING = True
AGGREGATE_HINTS = ("多少", "几条", "条数", "占比", "比例", "频率", "占多少", "统计")

