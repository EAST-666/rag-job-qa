# 岗位知识库问答：检索策略评测

用手上的 410 条招聘 JD 搭了个知识库问答，主要目的是把「切段长度」「召回条数」「召回算法」这些参数当成变量去测，而不是凭感觉调。

两个结论：

1. 切段从不切改成 300 字，输入 token 少了 63%，但生成耗时基本没动（2.2 秒左右）。瓶颈在模型侧，不在上下文长度。
2. 加上向量检索做混合召回，同义改写的题召回从 20% 提到 50%，但端到端 20 题仍然是 19/20 —— 瓶颈已经从「召回」挪到了「生成与判分」。

## 效果

| 指标 | 结果 |
|---|---|
| 20 题总分 | 19 / 20（A 9/10、B 5/5、C 5/5） |
| 召回·关键词型（10 题） | Recall@5 0.90、MRR 0.80（纯 BM25 时 0.90 / 0.72） |
| 召回·同义改写（10 题） | Recall@5 0.50、MRR 0.38（纯 BM25 时 0.20 / 0.20） |
| 平均输入 token | 855（不切段时 3046） |
| 检索耗时 | 2–4 ms（BM25）/ 20–40 ms（含向量），纯 CPU |
| 生成耗时 | 0.9–2.3 s |

题目和标准答案都在 `data/questions.json`，判分脚本 `ragjob/judge.py` 自动跑。题分三类：

- **A 类（10 题）**：答案在语料里，看能不能捞到、算对。例：出现频率最高的五个技能是什么
- **B 类（5 题）**：语料里没有，看会不会拒答。例：字节跳动杭州办公室在第几层楼
- **C 类（5 题）**：语料只写了一半，看会不会承认不确定。例：没写学历要求是不是就不卡学历

## 怎么跑（2026-11-30 升级版）

依赖：Python 3.12；MySQL 与 Redis 都是**可选**（不配也能跑，走 SQLite + 无缓存）。

```bash
# 0) 装依赖；key 放 key.txt（只写 key，不带引号、不要 BOM），或 export RAG_API_KEY_FILE=...
pip install -r requirements.txt

# 1) 语料：把 W2 的 229 条真实 JD 切成 JSONL 与检索块（BOSS 库可另导一份，可选）
python tools/build_jds.py
python tools/build_boss_jds.py

# 2) 建表 + 导入（不设 DATABASE_URL 就用本地 SQLite；MySQL 走 SQLAlchemy）
export DATABASE_URL='mysql+pymysql://root@127.0.0.1:3307/job_qa?charset=utf8mb4'
python tools/init_db.py --drop
python tools/import_jds.py --files data/jds.jsonl      --dataset w2_230
python tools/import_jds.py --files data/jds_boss.jsonl --dataset boss_1207

# 3) 统计类评测：改前只能靠检索（0/15），改后走 SQL（15/15）
python tools/eval_stats.py --arms bm25 vector --out data/eval_stats_before.json
python tools/eval_stats.py --arms sql         --out data/eval_stats.json

# 4) 召回评测：numpy 与 FAISS 两后端（逐题结果应完全一致）
python tools/eval_recall.py --backend numpy --out data/recall_numpy.json
python tools/eval_recall.py --backend faiss --out data/recall_faiss.json

# 5) 端到端 20 题（调 LLM）：本地检索 / LangChain 引擎 / FAISS 后端 / Redis 缓存两轮
python eval_20q.py --retriever hybrid --out data/eval20q_hybrid_before.json
python eval_20q.py --retriever hybrid --engine langchain --out data/eval20q_lc_after.json
python eval_20q.py --retriever hybrid --backend faiss --cache --repeat 2 --out data/eval20q_cache.json

# 6) 自然语言统计问答（自动路由到 SQL）
python tools/ask.py "提到 Python 的岗位有多少条？"
python tools/ask.py "薪资最高的岗位是什么？" --dataset boss_1207
```

不花钱的玩法：

```bash
python search_demo.py                            # 三条查询，看捞到哪些段
python gen_demo.py --dry                         # 只看拼出来的上下文
python eval_20q.py --dry --retriever hybrid      # 只跑检索与拼上下文
```

## 网页 Demo（Streamlit，可直接开给人看）

```bash
pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.port 8501
# 浏览器打开 http://127.0.0.1:8501
```

左侧可切两套语料：**W2 229 条**（原评测口径）与 **全量 1415 条**（W2 + BossHunter）。四个页签：

| 页签 | 内容 |
|---|---|
| 问答 | 路由（RAG / SQL）、耗时、召回段数、命中表；可勾选是否调大模型 |
| 检索过程 | 同一问题下 BM25 / 向量 / RRF 三列并排，看混合召回的取舍 |
| 查询日志 | 最近查询次数、P50/P95、按路由计数、每条问题的明细与 JSON 原文 |
| 评测结果 | 仓库里已有的实测 JSON（召回、统计、20 题端到端） |

## 查询日志

`ragjob/qlog.py`：每次 `answer()` 往 `data/query_log.jsonl` 追加一行 JSON（`RAG_QUERY_LOG` 可改路径），字段 `ts / question / route / dataset / elapsed_ms / n_hits / sql / intent / cache_hit / error / answer_chars`；文件超过 5 MB 自动改名留档。`qlog.summary(200)` 直接算最近查询数、P50/P95、按路由计数、报错数 —— 网页上的日志页就是拿它渲染的。

## 全量语料与两套召回数字

`tools/build_corpus_all.py` 把 W2 的 229 条与 BossHunter 导出的 1194 条按「标题 + 公司 + 正文前 80 字」去重合并成 `data/corpus_all.json`（**1415 条 / 3831 段**），`tools/build_index_all.py` 预计算向量与 FAISS 索引（CPU 上 bge-small-zh 编码 3831 段约 90 秒）。

| 语料 | 关键词型 Recall@5 / MRR | 改写型 Recall@5 / MRR |
|---|---|---|
| 229 条（761 段） | 1.00 / 0.82 | 0.50 / 0.45 |
| 全量 1415 条（3831 段） | 0.90 / 0.80 | 0.40 / 0.40 |

**扩语料后指标是往下走的**，原因有两个，都要主动讲：①干扰项从 761 段涨到 3831 段，检索本身就变难；②20 题的金标仍是按 229 条标的。小语料上的高分有虚高成分，全量口径更接近真实投递场景 —— 所以两个数都留着，面试里说清差异比只报好看的那个可信。

## 实验一：切段 0 / 300 / 500

同一查询、同一 top-k、同一模型，只改切段长度：

| 切段 | 上下文 | 输入 token | 检索 | 生成 |
|---|---|---|---|---|
| 不切 | 4951 字 | 3046 | 192 ms | 2181 ms |
| **300 字** | **1586 字** | **1138** | 287 ms | 2219 ms |
| 500 字 | 1851 字 | 1310 | 223 ms | 2259 ms |

- 输入 token 少了 63%，生成时间几乎没变，省的是钱不是时间
- 质量上 300 最好，能命中具体技术细节（切片、向量化、重排）；不切会整段糊进来，连公司的招聘广告都混进答案
- 切 500 时同一个岗位的多个片段会占满名额，答案退化成技能清单，所以加了 `--max-job` 限制

## 实验二：平台版 vs 代码版

同一个 Coze 对话流也跑了同一套题：

| | Coze 平台版 | 代码版 |
|---|---|---|
| A 类答对 | 6/10 → 8/10 → 9/10（手调了三轮 top-k） | 9/10（一次跑完） |
| B 类拒答 | 5/5 | 5/5 |
| 平均输入 token | 1629 | 855–870 |
| 检索耗时 | 295 ms | 2–4 ms |
| 能改什么 | 提示词、top-k | 检索算法、权重、判分规则、批量扫参 |

两边最后水平一样，但代码版能定位到平台版查不出来的问题，成本也低一半。

## 实验三：BM25 / 向量 / 混合 三种召回

向量用 `fastembed` + `BAAI/bge-small-zh-v1.5`（ONNX，512 维，CPU 就能跑），
两路结果用加权 RRF 融合（`1/(60+rank)`，BM25 权重 2、向量权重 1）。

两组题故意分开，因为它们考的东西不一样：

| 题组 | 策略 | Recall@5 | MRR |
|---|---|---|---|
| 关键词型（原题 10 条） | BM25 | 0.90 | 0.72 |
| | 向量 | 0.80 | 0.73 |
| | **混合** | 0.90 | **0.80** |
| 同义改写（10 条口语化提问） | BM25 | 0.20 | 0.20 |
| | 向量 | 0.50 | 0.32 |
| | **混合** | **0.50** | **0.38** |

三个经验：

- **等权混合会变差**。第一版 1:1 融合，关键词型 MRR 从 0.72 掉到 0.67 —— BM25 原本排第 1 的被向量那路挤到第 3。改成 2:1 才两头发都好。
- **统计类问题要单独路由**。问「多少条」「占比」时，向量会把语义相近的 JD 段顶上来、把统计段挤掉；这里保留了「统计段优先」的策略，并挑与问题词面重合最多的那条。
- **混合没有让端到端变好**。20 题还是 19/20，只是错题从 Q5（Python 条数）换成了 Q8（渠道数）。说明瓶颈不在召回，在生成与判分——这是下一步该动的地方。

## 没解决的问题

1. **统计类问题仍不稳**：`明确写 Python 的岗位有多少条` 在纯 BM25 下必错（Python 出现在 193 条 JD 里，IDF 接近 0）；混合召回能修好它，但 `这些岗位的样本来自哪几个渠道` 又掉了。根因是「用检索去解决统计问题」本身别扭，正解是按字段建结构化索引、用 SQL 算。
2. **跨文档**：`哪类岗位更强调 RAG，举个例子` 答不出具体岗位——统计在汇总文档，岗位名在明细文档，一次只能命中一边。
3. **判分器有偏差**：规则判分只认关键词和数字，换个说法可能就判错。19/20 是按这套规则算出来的，不是绝对值。
4. **语料有噪声**：实习僧页面正文混进过 JS 碎片（`"event_id":"lesson_"` 这种），用 `clean_text()` 清过，但清洗本身也可能误删。
5. **向量没做增量**：新增语料要整个重建 `data/vectors_bge_small_zh.npy`，1820 段还好，上万段就该上向量库了。

## 目录

```
ragjob/            核心代码
  config.py        路径、模型参数、提示词、阈值
  corpus.py        读语料、清洗、切段
  bm25.py          bigram 分词 + BM25 索引（带统计类查询的 boost）
  vector.py        fastembed + bge-small-zh 向量检索（.npy 缓存）
  hybrid.py        加权 RRF 融合 + 统计类问题路由
  generate.py      拼上下文、调 DeepSeek API
  judge.py         规则判分（A/B/C 三套）
  build_questions.py  20 题 + 标准答案 + 判分规则
data/questions.json            题库（20 题）
data/questions_paraphrase.json 同义改写题（10 条，测语义召回）
data/recall_result.json        召回评测结果
search_demo.py     检索演示，不调 API
gen_demo.py        单条问答，打印三段耗时
chunk_experiment.py 切段实验
eval_20q.py        20 题评测（--retriever bm25|hybrid）
inspect_retrieval.py 看某条查询为什么排成这样
tools/eval_recall.py  Recall@5 / MRR，两组题 × 三种策略
tools/build_report.py 导成 xlsx
```

## 语料

410 条杭州 AI 岗位 JD，来自 5 个渠道（24365、实习僧、51job、BOSS 截图、手工读的几条），去重并剔掉销售/硬件/算法岗后，按方向分成 10 份文档。语料里有公司名和联系方式，不放仓库里，脚本用 `RAG_CORPUS` 环境变量指到自己的数据。

## 2026-11-30 升级说明（口径变更，先看这条）

- 原 410 条语料（`corpus_v3.json`）随 DSH 11-28 版本更新删除，已无法恢复。现基线改用 `W2\01_知识库文档` 重建的 **230 条实存子集（229 条有效）**：01–04 各族被截到 45 条，来源/技能分布有偏，旧 README 里的数字不可直接与新数字对比。
- 新增：SQL 字段索引层 + 统计/聚合路由（`ragjob/{db,stats}.py`、`tools/eval_stats.py`）、FAISS 向量后端（`--backend faiss`）、LangChain 检索分支（`--engine langchain`）、Redis 缓存（`--cache`，不可用时降级内存字典）。
- 实测数字（改前→改后）、语料偏差、复跑命令见 `docs/upgrade-report.md`。

## 背景

找实习时顺手做的。手上有这么多 JD，与其做个聊天机器人，不如拿它测点能说清楚的东西。

模型 `deepseek-chat`，temperature 0.3；检索是 BM25（中文 bigram）+ bge-small-zh 向量，加权 RRF 融合。
