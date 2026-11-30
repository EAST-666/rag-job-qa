# 中文岗位知识库问答 · 技术升级报告

日期：2026-11-30
仓库：`D:\bangong\job-hunting\rag-job-qa`（原 `D:\bangong\求职\rag-job-qa`，目录改名后旧路径为 junction）
Python：`D:\bangong\job-hunting\.venv\Scripts\python.exe`

## 0. 先说结论

| 项 | 状态 | 关键数字（改前 → 改后） |
|---|---|---|
| ① SQL 字段索引层 + 统计路由 | 完成 | 统计类 15 题：**0/15（向量）/ 0/15（BM25）→ 15/15（SQL）**；旧项目 410 口径自评 2/15 |
| ② FAISS 向量库 | 完成 | 召回/MRR **完全不变**（向量 0.80/0.733；RRF 1.00/0.82）；索引 761×512 落盘 1.49 MB |
| ③ LangChain 检索分支 | 完成（新增分支，默认链路保留） | `eval_20q` **20/20 → 20/20**；P95 1889ms → 1726ms |
| ④ Redis 缓存 | 完成 | 第 2 轮 **20/20 且命中率 100%**，墙钟 23.4s → <0.1s，P95 2253ms → <1ms；断连自动降级内存字典 |

**语料口径必须先声明**：原 410 条语料的 `corpus_v3.json` 已随 DSH 11-28 版本更新（安装目录被覆盖删除）永久丢失，本次基线为 230 条实存子集，01–04 各族被截到 45 条，分布有偏，与旧 README 数字不可直接比。旧 README 的 410 条结论（如“统计类 15 题只对 2 题”）仅作历史参照。

---

## 1. 语料口径与偏差

### 1.1 截断事实

`D:\bangong\job-hunting\W2\01_知识库文档\` 9 个 txt 的 `##` 岗位块实测：

| 文件 | 文件头自称条数 | 实际块数 |
|---|---|---|
| 01_AI应用开发_Agent与RAG.txt | 178 | 45 |
| 02_提示词与评测.txt | 49 | 45 |
| 03_实施交付与解决方案.txt | 83 | 45 |
| 04_AI产品与运营.txt | 50 | 45 |
| 05_测试与质量.txt | 12 | 12 |
| 06_数据与算法.txt | 23 | 23 |
| 07_AIGC与内容创作.txt | 4 | 4 |
| 08_平台与技术支持.txt | 7 | 7 |
| 09_其他岗位.txt | 4 | 4 |
| **合计** | **410** | **230** |

重建后保留 **229 条**：剔除逻辑为「正文短于 80 字 / 无标题」共 0 条，另按 `company+title` 去重去掉 1 条重复（保留正文最长者）。没有做任何“挑选”，技能标签由 `ragjob/skills.py` 词表机械匹配（一条岗位每技能计一次），不是人工标注。

字段解析实测：城市 杭州 150 / 未标注 77 / 上海 2；学历 本科 119 / 硕士 47 / 未写 33 / 博士 15 / 大专 10 / 不限 5；来源 51job 152 / 实习僧 70 / 24365 7；类型 A 204 / B 25；薪资有值 130 条；经验有值 128 条；实习标记 61 条；技能平均 6.77 个/条；正文均长 716.9 字。`data\build_meta.json` 记录原始 230、保留 229、去重 1、耗时 0.19s，重跑 `jds.jsonl` 的 SHA256 与首次一致（构建可复现）。

### 1.2 与 410 聚合统计的偏差（`10_岗位画像统计汇总.txt`）

`tools\bias_report.py` → `data\bias_230_vs_410.json`。占比单位 %，括号为 410→230 的百分点差。

| 维度 | 410 | 230 | 差 |
|---|---|---|---|
| 类型 A（非 Coding） | 86.6 | 89.1 | +2.5 |
| 类型 B（要写代码） | 13.4 | 10.9 | -2.5 |
| 来源 24365 | 6.6 | 3.1 | -3.5 |
| 来源 实习僧 | 17.1 | 30.6 | **+13.5** |
| 来源 51job | 70.0 | 66.4 | -3.6 |
| 来源 BOSS 截图 | 5.1 | 0 | -5.1 |
| 来源 手工精读 | 1.2 | 0 | -1.2 |
| 学历 硕士 | 32.7 | 28.4 | -4.3 |
| 学历 本科 | 59.5 | 53.3 | -6.2 |
| 学历 未写 | 44.1 | 14.4 | **-29.7**（口径不同：410 按“文本出现次数”，230 用结构化字段为空/文本未提及） |

技能词频 Top10（410→230）：需求分析/沟通 67.1→71.2(+4.1)、算法/模型训练 57.8→65.1(+7.3)、Python 47.1→44.1(-3.0)、Agent/智能体 46.1→27.9(**-18.1**)、知识库/RAG 31.7→18.3(**-13.4**)、API/接口集成 30.5→23.1(-7.3)、Docker/部署 28.5→28.4(-0.2)、测试/质量保障 26.8→48.5(**+21.6**)、数据标注/治理 21.0→29.3(+8.3)、SQL 20.2→14.4(-5.8)。

偏差原因：01–04（AI 应用、提示词评测、实施交付、产品运营）被截断，而 05–09 完整，导致测试/标注类占比升高、Agent/RAG 类降低；来源上 24365 与 BOSS 样本损失、实习僧相对变多。**因此本报告所有“230 口径”数字都不能当作 410 条真实分布的结论。**

### 1.3 BOSS 直聘样本（仅 SQL 大样本演示，单独口径）

`D:\bangong\BossHunter\data\bosshunter.db` 的 jobs 表 1227 行，未删除 1207 行，保留 1205 行（2 条正文过短），导出 `data\jds_boss.jsonl`。该表 experience/education 列混有「5天/周」「3个月」等实习周期，识别不出的记 NULL/未写，只用于演示 SQL 层在千级数据上的聚合能力，**不与 230/410 混算**。

---

## 2. SQL 字段索引层（任务 ①）

### 2.1 动机

旧链路把所有 JD 切成文本段交给向量/BM25 检索，统计类问题（“提到 X 的岗位有多少条”“哪个渠道最多”）需要模型从检索到的几段里“读”出总数，既没有全量视野也不确定，这是旧评测统计类只有 2/15 的根因。结构化字段本来就在 JD 里，应当落表后用 COUNT/GROUP BY 回答。

### 2.2 实现

- `ragjob/skills.py`：技能同义词表（前 25 项对齐旧 410 的统计口径，另有 FastAPI/Docker/Linux/Git/多模态/爬虫/AIGC/运营等补充项），`extract_skills()` 英文按词边界、中文按子串，一条岗位每技能只计一次。
- `ragjob/db.py`：SQLAlchemy 2 模型
  - `jobs`：dataset / title / company / source / job_type / is_intern / city / district / salary_text / salary_min / salary_max / salary_unit / education / experience_min / experience_max / experience_text / text / raw_len，dataset、city、education、salary_min、is_intern、job_type、source、company 建索引；
  - `job_skills`：job_id(FK CASCADE) / dataset / skill，`Unique(job_id, skill)` + `Index(dataset, skill)`。
  - `DATABASE_URL` 环境变量，默认 `sqlite:///D:/bangong/job-hunting/rag-job-qa/data/job_qa.db`；未用 SQLite 方言特有语法，英文词边界统计在 SQLite 下注册 `REGEXP` 函数、MySQL 走原生 `REGEXP`。
- `tools/init_db.py`（`--drop` 重建）、`tools/import_jds.py`（按 dataset 先删后插，flush 取 id 写 job_skills，幂等）。
- `ragjob/stats.py`：规则式意图识别（`detect_intent`）+ SQL 执行（`run_intent`）+ 中文渲染（`render`）+ 纯 Python gold 口径（`py_count`）；覆盖 text_count / field_count / total / group_top / salary_max / salary_avg / salary_dist / city_dist / education_dist / source_dist / skill_dist / experience_dist。英文匹配用 `lower(text) REGEXP '(^|[^a-z0-9])term([^a-z0-9]|$)'`，中文用 LIKE。
- `tools/eval_stats.py`：从 `data\questions_50.json` 取 A 类 num>20 的 15 题，gold 在 230 条上按纯 Python 同口径重算（不信任原 410 标准），支持 `--arms bm25 vector hybrid sql all`。
- 路由接入：`ragjob/qa.py` 的 `answer()` 先走 `detect_intent`，命中即 SQL，SQL 异常回落检索；`tools/ask.py` 是可跑的问答入口（`--dataset`、`--llm`、`--no-stats`）。

### 2.3 数字（230 口径）

15 题 gold 与结果（`data\eval_stats.json`，字段 `gold[].n`）：

| 题 | 意图 | 230 gold | 410 旧标准 |
|---|---|---|---|
| 21 FastAPI | text_count | 2（0.9%） | 11（2.7%） |
| 22 Docker | text_count | 4（1.7%） | 19（4.6%） |
| 23 硕士 | text_count | 65（28.4%） | 134（32.7%） |
| 24 实习（intern 标记） | field_count | 61（26.6%） | 106（25.9%） |
| 25 评测/测评 | text_count | 39（17.0%） | 71（17.3%） |
| 26 标注 | text_count | 35（15.3%） | 47（11.5%） |
| 27 部署/上线 | text_count | 64（27.9%） | 140（34.1%） |
| 28 前端/Vue/React | text_count | 13（5.7%） | 42（10.2%） |
| 29 Java | text_count | 27（11.8%） | 67（16.3%） |
| 30 数据清洗/清洗 | text_count | 30（13.1%） | 44（10.7%） |
| 31 多轮/对话 | text_count | 10（4.4%） | 35（8.5%） |
| 32 知识库 | text_count | 17（7.4%） | 56（13.7%） |
| 33 工作流/Workflow | text_count | 10（4.4%） | 51（12.4%） |
| 34 SQL | text_count | 11（4.8%） | 39（9.5%） |
| 35 渠道最多 | group_top | 51job 152（66.4%） | 51job 287（70.0%） |

评测结果：

| arm | 通过 | 用时 |
|---|---|---|
| 纯向量（改前） | **0/15** | 13.99s |
| BM25（改前） | **0/15** | 14.55s |
| SQL 字段索引（改后） | **15/15** | 0.10s |

说明：向量基线答第 23 题时输出“提到硕士的岗位有 134 条”——正是 410 统计汇总里的旧数字，与 230 语料不符，因此 0/15 是口径正确导致的必然结果，不是模型能力退化。旧项目在 410 语料上的 agg 自评是 2/15（`agg_split.json`）。

SQL 问答实测（`tools\ask.py`，无需 LLM、确定性输出）：

- 230：`提到 Python 的岗位有多少条？` → 「Python 的岗位共 101 条，占 44.1%」（SQL：`SELECT COUNT(*) ... text LIKE '%Python%'`）。
- BOSS 1205 条：`岗位总数` → 1205；`哪个城市岗位最多` → 杭州 1198 条（99.4%）；`薪资最高的岗位` → 线上大模型训练师，上限 4.35 万/月；`哪些技能出现最多` → 需求分析/沟通 831、测试/质量保障 579、Agent/智能体 483、项目管理/交付 428、模型评测/badcase 326。

---

## 3. FAISS 向量库（任务 ②）

### 3.1 实现

`ragjob\vector.py` 改成 numpy / faiss 双后端，`backend` 由 `config.VECTOR_BACKEND` 决定（默认 numpy，`--backend faiss` 或环境变量切换），`VectorIndex.search()` 接口保持 `[(score, idx)]`，`encode()`/缓存逻辑不变。FAISS 用 `IndexFlatIP`，向量已 L2 归一化，内积即余弦；`search` 先取 `pool=max(k*5,50)` 再按 title 限流。

**踩坑（已解决）**：faiss 的 C++ `write_index/read_index` 打不开含中文的 Windows 路径（`faiss::FileIOWriter ... could not open`）。改为 `faiss.serialize_index(idx).tobytes()` 由 Python 写盘、`faiss.deserialize_index(np.frombuffer(...))` 读回，索引 `data\faiss_230.index`（1,558,573 B）。若以后把索引放到含中文的目录，仍建议用这个序列化方式。

向量重建：229 条切 761 段（含 410 统计汇总文档），bge-small-zh 512 维，实测 **16.36s** 建完（`data\vector_build_meta.json`），缓存 `data\vectors_230.npy`。原 410 条的 1820 段缓存条数对不上，已不可用（旧文件名被首轮重建覆盖，现统一用 `vectors_230.npy`，避免误用）。

### 3.2 召回数字（230 口径，两组各 10 题）

| 题组 | 策略 | Recall@5 | MRR |
|---|---|---|---|
| 原题-关键词型 | BM25 | 0.90 | 0.720 |
| 原题-关键词型 | 向量 numpy | 0.80 | 0.733 |
| 原题-关键词型 | 向量 faiss | 0.80 | 0.733 |
| 原题-关键词型 | RRF 混合 | **1.00** | **0.820** |
| 改写题-同义型 | BM25 | 0.30 | 0.250 |
| 改写题-同义型 | 向量 numpy | 0.40 | 0.283 |
| 改写题-同义型 | 向量 faiss | 0.40 | 0.283 |
| 改写题-同义型 | RRF 混合 | **0.50** | **0.450** |

numpy 与 faiss 逐题结果完全一致（`data\recall_numpy.json` 与 `data\recall_faiss.json`）。**诚实说明**：在 761 段这个量级，FAISS 没有速度收益（微基准：761 段 search-only numpy 0.022ms vs faiss 0.059ms；端到端 2.25ms vs 2.26ms；合成 5 万条 512 维 numpy 2.412ms vs faiss 2.692ms）。换 FAISS 的价值是索引可落盘、边界清楚、为扩容做准备，不是提速——报告不把它包装成性能优化。

---

## 4. LangChain 检索（任务 ③）

新增 `ragjob\lc_retriever.py`：`FastEmbedEmbeddings` 适配现有 bge 向量；`ChunkFAISSRetriever(BaseRetriever)` 包 `langchain_community.vectorstores.FAISS`（`distance_strategy=MAX_INNER_PRODUCT`、`normalize_L2=False`，因为向量已归一化，开 L2 会告警且无意义）；`similarity_search_with_score` 在 langchain 内部就是内积本身，不需要取负。

`eval_20q.py` 新增 `--engine legacy|langchain`（默认 legacy，原链路完全保留）、`--backend numpy|faiss`、`--cache`、`--repeat`。hybrid 检索器按 engine 选实现，其余（判分、题集、输出格式）不变。

| 指标 | 改前（legacy） | 改后（langchain） |
|---|---|---|
| 通过 | 20/20（A10/B5/C5） | **20/20（A10/B5/C5）** |
| P50 | 1015ms | 1055ms |
| P95 | 1889ms | **1726ms** |
| 检索 P95 | 4ms | 5ms |
| 生成 P95 | 1886ms | 1723ms |
| 墙钟 | —（单轮约 21.6s 累计） | 23.06s |

结果不掉；P95 差异主要来自 LLM 输出长度/网络抖动，单轮样本不足以下“更快”的结论。`tools\_probe_lc.py` 对 3 个问题核对过 langchain 与本地检索 top-5 完全一致，保证包一层没有改变排序。

---

## 5. Redis 缓存（任务 ④）

`ragjob\cache.py`：懒连接，`socket_connect_timeout=0.2`；key = `scope:sha256(scope|question|topk)[:24]`（问句 + topk 哈希，向量缓存 scope=vec、问答 scope=qa）；TTL 默认 3600s（`RAG_CACHE_TTL`）。Redis 不可用时 `try/except` 退回进程内字典（同样带 TTL），主流程不报错；`stats()` 暴露 backend / degraded / hits / misses / hit_rate。

实测 `eval_20q.py --retriever hybrid --backend faiss --cache --repeat 2`（20 题 × 2 轮，同一批问题）：

| 轮次 | 通过 | 墙钟 | P50 | P95 | 缓存 |
|---|---|---|---|---|---|
| pass1（冷） | 20/20 | 23.4s | 1083ms | 2253ms | 0 命中 / 40 未命中（20 向量 + 20 问答），命中率 0% |
| pass2（热） | 20/20 | **0.0s**（<0.1s） | 0ms | **0ms（单题 <1ms）** | 20 命中 / 0 未命中，命中率 **100%** |

Redis 侧确认 `backend=redis`、`degraded=False`、库内存在 `qa:*` 键。降级验证：把 `REDIS_URL` 指到 `127.0.0.1:6399`（无人监听）后，`set/get` 正常返回，`stats()` 显示 `backend=memory, degraded=True`，日志打印 `Timeout connecting to server`，问答流程不受影响。

注意：本轮期间 Redis 因目录迁移重启过一次（库被清空），上面的数字是同一次两轮 run 的连续结果，未混用。

---

## 6. 改动文件清单（完整路径）

新增：

- `D:\bangong\job-hunting\rag-job-qa\ragjob\skills.py`
- `D:\bangong\job-hunting\rag-job-qa\ragjob\db.py`
- `D:\bangong\job-hunting\rag-job-qa\ragjob\stats.py`
- `D:\bangong\job-hunting\rag-job-qa\ragjob\cache.py`
- `D:\bangong\job-hunting\rag-job-qa\ragjob\lc_retriever.py`
- `D:\bangong\job-hunting\rag-job-qa\ragjob\qa.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\build_jds.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\build_boss_jds.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\init_db.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\import_jds.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\eval_stats.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\ask.py`
- `D:\bangong\job-hunting\rag-job-qa\tools\bias_report.py`
- `D:\bangong\job-hunting\rag-job-qa\docs\upgrade-report.md`（本文件）

修改：

- `D:\bangong\job-hunting\rag-job-qa\ragjob\config.py`（VECTOR_CACHE/FAISS_INDEX/VECTOR_BACKEND/DATABASE_URL/REDIS_URL/CACHE_TTL，CORPUS 缺失回落 `data/corpus_230.json`，STATS_DOC 改相对路径）
- `D:\bangong\job-hunting\rag-job-qa\ragjob\vector.py`（numpy/faiss 双后端）
- `D:\bangong\job-hunting\rag-job-qa\ragjob\hybrid.py`（删除重复 import）
- `D:\bangong\job-hunting\rag-job-qa\eval_20q.py`（--engine/--backend/--cache/--repeat、passes 统计）
- `D:\bangong\job-hunting\rag-job-qa\tools\eval_recall.py`（--backend/--out）
- `D:\bangong\job-hunting\rag-job-qa\README.md`（补升级说明与口径提示）

生成数据（未提交）：`data\jds.jsonl`、`data\corpus_230.json`、`data\jds_boss.jsonl`、`data\build_meta.json`、`data\build_meta_boss.json`、`data\job_qa.db`、`data\vectors_230.npy`、`data\faiss_230.index`、`data\vector_build_meta.json`、`data\eval_stats.json`、`data\eval_stats_before.json`、`data\eval20q_hybrid_before.json`、`data\eval20q_lc_after.json`、`data\eval20q_cache.json`、`data\recall_numpy.json`、`data\recall_faiss.json`、`data\bias_230_vs_410.json`、`data\bench_vector.json`。

未 commit、未 push；未触碰 `D:\bangong\job-hunting\customer-service-agent`。

---

## 7. 复跑命令（可直接复制）

```powershell
cd D:\bangong\job-hunting\rag-job-qa
$PY = "D:\bangong\job-hunting\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

# 1) 重建 230 条结构化语料 + BOSS 演示语料
& $PY tools\build_jds.py
& $PY tools\build_boss_jds.py

# 2) 建表并导入（幂等；--drop 会清空）
& $PY tools\init_db.py --drop
& $PY tools\import_jds.py --dataset w2_230 --path data\jds.jsonl
& $PY tools\import_jds.py --dataset boss_1207 --path data\jds_boss.jsonl

# 3) 统计类评测：改前（bm25/向量）与改后（SQL）
& $PY tools\eval_stats.py --arms bm25 vector --out data\eval_stats_before.json
& $PY tools\eval_stats.py --arms sql --out data\eval_stats.json

# 4) 召回评测：numpy 与 faiss 对照
& $PY tools\eval_recall.py --backend numpy --out data\recall_numpy.json
& $PY tools\eval_recall.py --backend faiss --out data\recall_faiss.json

# 5) 20 题问答：基线 / LangChain / Redis 缓存两轮
& $PY eval_20q.py --retriever hybrid --out data\eval20q_hybrid_before.json
& $PY eval_20q.py --retriever hybrid --engine langchain --out data\eval20q_lc_after.json
& $PY eval_20q.py --retriever hybrid --backend faiss --cache --repeat 2 --out data\eval20q_cache.json

# 6) 偏差量化 + 单条问答（SQL 路由）
& $PY tools\bias_report.py
& $PY tools\ask.py "提到 Python 的岗位有多少条？"
& $PY tools\ask.py "薪资最高的岗位是什么？" --dataset boss_1207
```

说明：步骤 5 需要 `key.txt` 里的 DeepSeek key 且会消耗 API；步骤 3/4 不调 LLM。Redis 未启动时会自动降级，不影响结果。

---

## 8. 未完成 / 限制（如实记录）

1. **原 410 条语料永久丢失**：`corpus_v3.json` 与生成它的抓取中间文件均随 DSH 更新删除，无法恢复；旧 README 的召回/问答/统计数字不能与新口径对比，只能引用 `10_岗位画像统计汇总.txt` 的聚合统计做偏差说明（已做）。
2. **230 子集有偏**：01–04 各截到 45 条、来源与技能分布偏移（见 §1.2），所以“230 口径”的统计结论不外推到 410 或真实市场。
3. **FAISS 无提速**：761 段规模实测与 numpy 持平甚至略慢，只解决索引持久化与扩容；未做大库（十万级）压测。
4. **LangChain 仅新分支**：默认仍是 legacy（原链路），`--engine langchain` 实测 20/20；未把默认切过去，避免引入不必要风险。
5. **统计路由默认只在 `ragjob.qa.answer()`/`tools/ask.py` 生效**，没有直接塞进 `eval_20q.py`：该脚本 A 类 gold 仍是 410 标准，若开路由会用 230 数字对 410 标准，必然掉分，属于口径错配而非功能问题。
6. **MySQL 未实测**：机器上 MySQL 尚未装好；代码只用 SQLAlchemy 通用语法（英文词边界在 MySQL 用原生 REGEXP），用户装好后用同一个 `DATABASE_URL` 切换即可，未在 MySQL 上跑过导入与聚合。
7. **BOSS 数据集标签**：统计库中 dataset 记为 `boss_1207`，实际保留 1205 条（1207 行里 2 条正文过短），命名按抓取行数，报告已注明。
8. **环境变更**：`D:\bangong\求职` 已改名 `D:\bangong\job-hunting`（旧路径 junction 仍可用），本报告与复跑命令统一用新路径；Redis 因迁移重启过一次，缓存被清空（不影响冷/热两轮对比，因为两轮在同一进程内连续跑）。
