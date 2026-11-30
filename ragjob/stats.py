# -*- coding: utf-8 -*-
"""统计/聚合意图识别 + SQL 执行。

为什么需要它：JD 的结构化字段（学历/城市/薪资/经验/来源/技能）已经在 job_qa.db 里，
「多少条 / 占比 / 哪个最多 / 薪资分布」这类问题应该 COUNT/GROUP BY 出确定数字，
而不是让向量检索从几百段 JD 里"读"出来——那是旧链路统计题只有 2/15 的根因。

路由是规则式的（可解释、可复跑），命不中就走原来的检索链路，不影响普通问答。
"""
import re
from collections import Counter
from statistics import median

from sqlalchemy import func, not_

from . import config
from .db import Job, JobSkill, session_scope
from .skills import (DUTY_SKILLS, TECH_STACK, TECH_STACK_CAP, TECH_STACK_HARD,
                     TECH_TAGS, TECH_CORE)

COUNT_HINT = re.compile(r"多少条|几条|多少个|条数|数量|占比|比例|占多少|有多少")
QUOTED = re.compile(r"[「“\"]([^」”\"]{1,20})[」”\"]")
LATIN_WORD = re.compile(r"^[A-Za-z0-9+#.]+$")

# 只在明确"数量/占比"语境下才当实体的词（避免普通问答被误路由）
TERMS = ["FastAPI", "Docker", "硕士", "本科", "博士", "评测", "测评", "标注", "部署", "上线",
         "前端", "Vue", "React", "Java", "数据清洗", "清洗", "多轮", "对话", "知识库",
         "工作流", "Workflow", "SQL", "Python", "RAG", "Agent", "智能体", "LangChain",
         "Dify", "Coze", "扣子", "MCP", "n8n", "实习"]

FIELD_INTENTS = [
    ("job_type_A", re.compile(r"(非\s*Coding|型\s*A|类型\s*A)")),
    ("job_type_B", re.compile(r"(要写代码|型\s*B|类型\s*B)")),
]

DIST_INTENTS = [
    ("city_dist", re.compile(r"(城市|地区).*(分布|占比)|哪些城市|城市分布")),
    ("education_dist", re.compile(r"学历.*(分布|占比)|学历分布")),
    ("source_dist", re.compile(r"(渠道|来源).*(分布|占比)|渠道分布|来源分布")),
    ("skill_dist", re.compile(r"(技能|技术栈|技术|能力).*(分布|最多|排名|有哪些|哪些|要会|需要|要求)|哪些(技能|技术|技术栈)|要会哪些|需要(什么|哪些)技术|用什么(技术|框架)|(最常|最多|经常|普遍).*(技术|技能)|常用(技术|技能|工具)|技术栈|要(会|掌握)(什么|哪些)|会(什么|哪些)(技术|技能)")),
    ("experience_dist", re.compile(r"经验.*(分布|占比)|工作年限")),
    ("salary_dist", re.compile(r"薪(资|酬).*(分布|区间|范围|水平)|薪资分布")),
]

SALARY_INTENTS = [
    ("salary_max", re.compile(r"最高.*(薪|工资)|薪资最高|工资最高")),
    ("salary_avg", re.compile(r"平均.*(薪|工资)|薪资平均")),
]


def normalize_term(t: str) -> str:
    return t.strip().strip("，。？?；;：:")


def detect_intent(question: str):
    """返回 intent dict 或 None（None = 不路由，走检索）。"""
    q = question.strip()
    ql = q.lower()

    # 1) 来源/渠道、城市、学历「哪个最多」
    if re.search(r"哪个(渠道|来源)|(渠道|来源).*最多|最多.*(渠道|来源)", q):
        return {"q": q, "kind": "group_top", "field": "source", "label": "来源渠道最多",
                "top_label": "渠道"}
    if re.search(r"哪个城市|哪座城市|城市.*最多", q):
        return {"q": q, "kind": "group_top", "field": "city", "label": "城市最多", "top_label": "城市"}
    if re.search(r"哪个学历|学历.*最多", q):
        return {"q": q, "kind": "group_top", "field": "education", "label": "学历最多",
                "top_label": "学历"}

    # 2) 薪资聚合
    for kind, pat in SALARY_INTENTS:
        if pat.search(q):
            return {"q": q, "kind": kind, "label": "薪资" + ("最高" if kind == "salary_max" else "平均")}
    for kind, pat in DIST_INTENTS:
        if pat.search(q):
            return {"q": q, "kind": kind, "label": kind}

    # 3) 实习（必须早于「实习」当作普通词）
    if re.search(r"实习", q) and COUNT_HINT.search(q):
        return {"q": q, "kind": "field_count", "field": "is_intern", "value": True,
                "label": "明确写了实习"}

    # 4) 岗位类型
    for kind, pat in FIELD_INTENTS:
        if pat.search(q) and COUNT_HINT.search(q):
            return {"q": q, "kind": "field_count", "field": "job_type",
                    "value": "A" if kind.endswith("A") else "B", "label": kind}

    # 5) 引号里的词：「评测」或「测评」
    quoted = [normalize_term(x) for x in QUOTED.findall(q)]
    if quoted and (COUNT_HINT.search(q) or "提到" in q):
        return {"q": q, "kind": "text_count", "terms": quoted, "mode": "any",
                "label": "或".join(quoted)}

    # 6) 括号里的枚举：前端框架（前端/Vue/React）
    m = re.search(r"[（(]([^）)]{2,40})[）)]", q)
    if m and COUNT_HINT.search(q):
        parts = [normalize_term(x) for x in re.split(r"[/、,，]", m.group(1)) if normalize_term(x)]
        if parts:
            return {"q": q, "kind": "text_count", "terms": parts, "mode": "any",
                    "label": "或".join(parts)}

    # 7) 题面里出现的已知实体（FastAPI / Docker / 硕士 / Java / SQL ...）
    if COUNT_HINT.search(q):
        hits = [t for t in TERMS if t.lower() in ql]
        # 去掉被更长词包含的短词（如「数据清洗」命中时不要再算「清洗」）
        hits = [h for h in hits if not any(h != o and h in o for o in hits)]
        if hits:
            return {"q": q, "kind": "text_count", "terms": hits, "mode": "any",
                    "label": "或".join(hits)}
        if re.search(r"岗位.*(多少|几条|数量)|一共.*(多少|几条)|总共有", q):
            return {"q": q, "kind": "total", "label": "岗位总数"}
    return None


def _text_clause(term: str):
    """中文用 LIKE（子串即语义）；英文词用 REGEXP 卡词边界，
    避免 SQL 命中 MySQL、Java 命中 JavaScript。"""
    if LATIN_WORD.match(term):
        pat = r"(^|[^a-z0-9])" + re.escape(term.lower()) + r"([^a-z0-9]|$)"
        return func.lower(Job.text).op("REGEXP")(pat)
    return Job.text.ilike(f"%{term}%")


def _base(s, dataset: str):
    return s.query(Job).filter(Job.dataset == dataset)


def run_intent(intent: dict, dataset: str = "w2_230", url: str = None) -> dict:
    """在 SQL 层执行意图，返回 {n, total, pct, text, sql, ...}。"""
    with session_scope(url) as s:
        total = _base(s, dataset).count()
        kind = intent["kind"]
        out = {"kind": kind, "total": total, "label": intent.get("label", "")}

        if kind == "total":
            out.update(n=total)
        elif kind == "text_count":
            from sqlalchemy import or_
            clauses = [_text_clause(t) for t in intent["terms"]]
            cond = or_(*clauses) if intent.get("mode", "any") == "any" else None
            q = _base(s, dataset)
            if cond is not None:
                q = q.filter(cond)
            else:
                for c in clauses:
                    q = q.filter(c)
            out.update(n=q.count())
            out["sql"] = f"SELECT COUNT(*) FROM jobs WHERE dataset='{dataset}' AND (" + \
                         " OR ".join(f"text LIKE '%{t}%'" for t in intent["terms"]) + ")"
        elif kind == "field_count":
            col = getattr(Job, intent["field"])
            out.update(n=_base(s, dataset).filter(col == intent["value"]).count())
            out["sql"] = f"SELECT COUNT(*) FROM jobs WHERE dataset='{dataset}' AND {intent['field']}={intent['value']!r}"
        elif kind == "group_top":
            col = getattr(Job, intent["field"])
            rows = (s.query(col, func.count(Job.id)).filter(Job.dataset == dataset)
                    .group_by(col).order_by(func.count(Job.id).desc()).limit(5).all())
            top = rows[0] if rows else (None, 0)
            out.update(n=top[1], top=top[0], rows=[[r[0], r[1]] for r in rows],
                       top_label=intent.get("top_label", "渠道"))
            out["sql"] = f"SELECT {intent['field']}, COUNT(*) FROM jobs WHERE dataset='{dataset}' GROUP BY {intent['field']} ORDER BY 2 DESC"
        elif kind in ("salary_max", "salary_avg", "salary_dist"):
            q = _base(s, dataset).filter(Job.salary_min.isnot(None))
            if kind == "salary_max":
                job = q.order_by(Job.salary_max.desc()).first()
                out.update(n=1, top_title=job.title if job else "", top_company=job.company if job else "",
                           top_salary=job.salary_max if job else None)
            else:
                vals = [(r.salary_min + (r.salary_max or r.salary_min)) / 2 for r in q.all()]
                out.update(n=len(vals), avg=round(sum(vals) / len(vals), 2) if vals else None,
                           med=round(median(vals), 2) if vals else None,
                           min=min(vals) if vals else None, max=max(vals) if vals else None)
            out["sql"] = f"SELECT salary_min, salary_max FROM jobs WHERE dataset='{dataset}' AND salary_min IS NOT NULL"
        elif kind.endswith("_dist"):
            field = {"city_dist": "city", "education_dist": "education", "source_dist": "source",
                     "experience_dist": "experience_min", "skill_dist": None}.get(kind)
            if kind == "skill_dist":
                rows = (s.query(JobSkill.skill, func.count(JobSkill.job_id))
                        .join(Job, Job.id == JobSkill.job_id)
                        .filter(Job.dataset == dataset)
                        .group_by(JobSkill.skill).order_by(func.count(JobSkill.job_id).desc())
                        .limit(60).all())
                qtext = intent.get("q") or intent.get("raw") or ""
                want_tech = bool(re.search(r"技术栈|技术|框架|工具链|会哪些|会什么|用什么|技能|要会|掌握", qtext))
                if want_tech:
                    topics = detect_topics(intent.get("q") or q)
                    rows, _total = _tech_rows_ranked(s, dataset, topics, 30)
                    rows = [[k, v, (1 if r else 0)] for k, v, r, _c in rows]
                    cap = _tech_stack_rows(s, dataset, 4, TECH_STACK_CAP)
                    out["scope"] = "tech"
                    out["label"] = "具体技术栈（语言/框架/工具）"
                    out["cap_rows"] = [[r[0], r[1]] for r in cap]
                    out["topics"] = sorted(topics)
                else:
                    out["scope"] = "all"
                rows = rows[:15]
            else:
                col = getattr(Job, field)
                rows = (s.query(col, func.count(Job.id)).filter(Job.dataset == dataset)
                        .group_by(col).order_by(func.count(Job.id).desc()).limit(15).all())
            if out.get("scope") == "tech":
                out.update(rows=[list(r[:3]) for r in rows])
            else:
                out.update(rows=[[r[0], r[1]] for r in rows])
            if kind == "skill_dist" and out.get("scope") == "tech":
                out["sql"] = ("-- 每个技术名在 JD 正文里的命中岗位数（同义词合并，逐条 LIKE 计数）\n"
                              "-- 例：Python\nSELECT COUNT(*) FROM jobs WHERE dataset='" + dataset +
                              "' AND (lower(text) LIKE '%python%')")
            else:
                out["sql"] = f"SELECT {field or 'skill'}, COUNT(*) FROM jobs WHERE dataset='{dataset}' GROUP BY 1 ORDER BY 2 DESC"
        else:
            raise ValueError(f"unknown intent: {kind}")

    n = out.get("n") or 0
    out["pct"] = round(n / total * 100, 1) if total else 0.0
    out["text"] = render(out)
    return out





TOPIC_RULES = [
    ("agent", r"agent|智能体|智能代理|工作流|自动化流程|function call|mcp"),
    ("rag", r"rag|检索|知识库|向量|召回|embedding"),
    ("eval", r"评测|评估|测评|badcase|标注质量|效果验证"),
    ("deploy", r"部署|运维|docker|k8s|容器|上线|交付"),
    ("backend", r"后端|服务端|接口|api|并发|性能|数据库"),
    ("finetune", r"微调|训练|lora|sft"),
    ("multimodal", r"多模态|视觉|图像|语音"),
    ("frontend", r"前端|vue|react|页面"),
]


def detect_topics(q: str) -> set:
    ql = (q or "").lower()
    return {tag for tag, pat in TOPIC_RULES if re.search(pat, ql)}

def _tech_stack_rows(s, dataset: str, limit: int = 15, stack=None):
    """按 TECH_STACK 词表统计「提到该技术的岗位数」，返回 [(技术名, 岗位数)]。"""
    from .db import Job as _Job
    texts = [r[0] or "" for r in s.query(_Job.text).filter(_Job.dataset == dataset).all()]
    low = [t.lower() for t in texts]
    rows = []
    for name, syns in (stack or TECH_STACK_HARD).items():
        pats = [x.lower() for x in syns]
        n = sum(1 for t in low if any(p in t for p in pats))
        if n:
            rows.append((name, n))
    rows.sort(key=lambda x: (-x[1], x[0]))
    return rows[:limit]


def render(out: dict) -> str:
    kind, n, total, pct = out["kind"], out.get("n") or 0, out["total"], out["pct"]
    if kind == "total":
        return f"当前语料共 {total} 条岗位。"
    if kind == "group_top":
        return f"{out.get('top_label', '渠道')}最多的是 {out.get('top')}，共 {n} 条，占 {pct}%。"
    if kind == "salary_max":
        return (f"薪资最高的是「{out.get('top_title')}」（{out.get('top_company')}），"
                f"上限 {out.get('top_salary')} 万/月；有薪资数据的岗位 {out['total']} 条中筛选。")
    if kind == "salary_avg":
        return (f"有薪资数据的 {n} 条岗位，平均月薪 {out.get('avg')} 万，中位数 {out.get('med')} 万，"
                f"区间 {out.get('min')}–{out.get('max')} 万。")
    if kind == "salary_dist":
        return (f"有薪资数据的 {n} 条岗位，中位月薪 {out.get('med')} 万，"
                f"平均 {out.get('avg')} 万，区间 {out.get('min')}–{out.get('max')} 万。")
    if kind.endswith("_dist"):
        top = "、".join(f"{r[0]}({r[1]}条)" for r in (out.get("rows") or [])[:5])
        rows = out.get("rows", [])
        if out.get("scope") == "tech" and rows:
            topics = out.get("topics") or []
            sep = "、"
            rel = [f"{k}({v}条)" for k, v, r in rows if r]
            other = [f"{k}({v}条)" for k, v, r in rows if not r]
            head = sep.join(topics) if topics else ""
            msg = ""
            if rel:
                msg += "和你问的「" + head + "」直接相关的技术：" + sep.join(rel) + "。"
            elif head:
                msg += ("和「" + head + "」没有一一对应的具体技术名（这类需求更多是能力与流程），"
                        "看下面的常见技术更准。")
            if other:
                msg += "\n其他常见技术：" + sep.join(other) + "。"
            msg += "\n（排序：先看与问题的相关度，再看技术本身的核心度，最后才看出现次数。）"
            return msg
        return f"分布前五：{top}。"
    label = out.get("label") or "符合条件"
    return f"「{label}」的岗位共 {n} 条，占 {pct}%。"


# ---------------- 纯 Python 口径（评测 gold 用，独立于 SQL 实现） ----------------
def py_text_has(text: str, term: str) -> bool:
    if LATIN_WORD.match(term):
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", text, re.I):
            return True
        return False
    return term in text


def py_count(rows, intent):
    kind = intent["kind"]
    total = len(rows)
    if kind == "total":
        n = total
    elif kind == "text_count":
        def hit(r):
            return any(py_text_has(r["text"], t) for t in intent["terms"])
        n = sum(1 for r in rows if hit(r))
    elif kind == "field_count":
        n = sum(1 for r in rows if r.get(intent["field"]) == intent["value"])
    elif kind == "group_top":
        n = Counter(r.get(intent["field"]) for r in rows).most_common(1)[0][1]
    else:
        n = 0
    return n, total, round(n / total * 100, 1) if total else 0.0

def _tech_rows_ranked(s, dataset: str, topics: set, limit: int = 30):
    """[(技术名, 岗位数, 是否相关, 核心度)]，按「相关 > 核心度 > 覆盖数」排序。"""
    from collections import Counter

    cnt = Counter()
    total = 0
    for (text,) in s.query(Job.text).filter(Job.dataset == dataset).all():
        total += 1
        low = (text or "").lower()
        for name, syns in TECH_STACK_HARD.items():
            if any(sy in low for sy in syns):
                cnt[name] += 1
    rows = []
    for name, n in cnt.items():
        tags = TECH_TAGS.get(name, set())
        rel = bool(topics & tags) if topics else False
        rows.append((name, n, rel, TECH_CORE.get(name, 0.6)))
    rows.sort(key=lambda r: (r[2], r[3], r[1]), reverse=True)
    return rows[:limit], total
