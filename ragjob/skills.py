# -*- coding: utf-8 -*-
"""技能词表与抽取。

为什么单独放一个模块：建库（tools/build_jds.py）、SQL 导入（tools/import_jds.py）、
统计汇总生成（tools/build_stats_doc.py）三处必须用同一套词表和同一条计数口径，
否则「SQL 统计出来的 Python 条数」和「检索用的统计段里的 Python 条数」会对不上。

口径：
- 匹配范围 = 岗位标题 + 公司名 + 正文；
- 英文词大小写不敏感，按「词边界」匹配（避免 RAG 命中 storage 之类）；
- 中文词按子串匹配；
- 一条岗位同一个规范技能只计 1 次（同义词归并）；
- 只收录下表里的规范技能，不做开放式抽词（可复现，换语料不会漂）。
"""
import re
from typing import Dict, List

# 规范技能名 -> 同义词/匹配词。顺序即统计汇总里的展示顺序（前 25 个对齐旧 410 口径）。
# 职责 / 软技能 / 业务类：问「技术栈」时不应算进技术名词
DUTY_SKILLS = {
    "需求分析 / 沟通",
    "测试 / 质量保障",
    "项目管理 / 交付",
    "数据标注 / 治理",
    "产品 / 用户研究",
    "投放 / 增长",
    "短视频 / 直播",
    "剪辑 / 后期",
    "数据分析 / Excel",
}


# 具体技术栈（问「技术栈」时优先给这些名字，而不是「Agent / 智能体」这类类别）
TECH_STACK: Dict[str, List[str]] = {
    "Python": ["Python"],
    "LangChain": ["LangChain"],
    "LangGraph": ["LangGraph"],
    "Dify / Coze": ["Dify", "Coze", "扣子"],
    "RAG": ["RAG", "检索增强", "知识库"],
    "向量库 (FAISS/Milvus/Chroma)": ["FAISS", "Milvus", "Chroma", "Weaviate", "Qdrant", "pgvector"],
    "向量模型 (bge/m3e)": ["bge", "m3e", "text-embedding", "Embedding 模型"],
    "重排 (rerank)": ["rerank", "重排", "bge-reranker"],
    "Prompt 工程": ["Prompt", "提示词", "提示工程"],
    "Function Calling": ["Function Calling", "Function Call", "工具调用"],
    "Agent 框架": ["Agent", "智能体", "Agentic"],
    "MCP": ["MCP"],
    "工作流编排": ["工作流", "Workflow", "编排"],
    "SQL / 数据库": ["SQL", "MySQL", "PostgreSQL", "SQLite"],
    "Redis": ["Redis"],
    "Docker": ["Docker", "容器"],
    "Kubernetes": ["K8s", "Kubernetes"],
    "FastAPI / Flask": ["FastAPI", "Flask"],
    "Linux": ["Linux", "Shell", "命令行"],
    "Git": ["Git", "GitHub", "GitLab"],
    "Java": ["Java"],
    "前端 (Vue/React)": ["Vue", "React", "前端"],
    "模型微调 (LoRA/SFT)": ["LoRA", "SFT", "微调", "fine-tune"],
    "推理部署 (vLLM/Ollama)": ["vLLM", "Ollama", "TensorRT", "ONNX"],
    "模型评测": ["评测", "测评", "badcase", "bad case", "Benchmark"],
    "多模态": ["多模态", "图文", "视觉语言", "VLM"],
}


SKILL_SYNONYMS: Dict[str, List[str]] = {
    "需求分析 / 沟通": ["需求分析", "需求调研", "需求梳理", "沟通", "跨部门", "协作", "对接"],
    "算法 / 模型训练": ["算法", "模型训练", "训练", "深度学习", "机器学习", "微调", "LoRA", "SFT"],
    "Python": ["Python"],
    "Agent / 智能体": ["Agent", "智能体", "Agentic", "多智能体"],
    "知识库 / RAG": ["RAG", "检索增强", "知识库", "向量检索", "向量数据库", "知识图谱"],
    "API / 接口集成": ["API", "接口", "集成", "联调"],
    "Docker / 部署": ["Docker", "容器", "K8s", "Kubernetes", "部署", "上线"],
    "测试 / 质量保障": ["测试", "质量保障", "质量", "QA"],
    "数据标注 / 治理": ["标注", "数据治理", "数据质量", "数据清洗"],
    "SQL / 数据库": ["SQL", "MySQL", "PostgreSQL", "数据库", "Redis", "MongoDB"],
    "Prompt / 提示词工程": ["Prompt", "提示词", "提示工程"],
    "数据分析 / Excel": ["数据分析", "Excel", "Tableau", "PowerBI", "Power BI", "BI"],
    "Java": ["Java"],
    "模型评测 / badcase": ["评测", "测评", "badcase", "bad case", "评估", "Benchmark"],
    "Function Calling / 工具调用": ["Function Calling", "Function Call", "工具调用"],
    "工作流编排": ["工作流", "Workflow", "编排"],
    "前端 (Vue/React)": ["前端", "Vue", "React"],
    "LangChain": ["LangChain"],
    "Dify": ["Dify"],
    "AI 编程工具 (Cursor 等)": ["Cursor", "Copilot", "Claude Code", "Codex", "AI 编程", "AI编程"],
    "MCP": ["MCP"],
    "LangGraph": ["LangGraph"],
    "LlamaIndex": ["LlamaIndex"],
    "Coze / 扣子": ["Coze", "扣子"],
    "n8n": ["n8n"],
    # 以下为补充技能：230 条里出现较多、且对求职判断有用，但不参与「前 25 项」对照
    "FastAPI": ["FastAPI"],
    "Flask": ["Flask"],
    "Linux": ["Linux", "Unix"],
    "Git": ["Git"],
    "多模态": ["多模态", "图文", "视觉"],
    "NLP": ["NLP", "自然语言处理"],
    "CV / OCR": ["计算机视觉", "OCR", "图像识别", "目标检测"],
    "爬虫": ["爬虫", "数据采集"],
    "推荐 / 搜索": ["推荐系统", "推荐算法", "搜索", "召回"],
    "AIGC": ["AIGC", "生成式", "文生图", "文生视频"],
    "短视频 / 直播": ["短视频", "直播", "抖音", "快手"],
    "内容运营": ["内容运营", "新媒体", "账号运营"],
    "产品 / 用户研究": ["产品经理", "用户研究", "竞品分析", "需求文档", "PRD"],
    "项目管理 / 交付": ["项目管理", "交付", "实施", "售前", "解决方案"],
    "客服 / 知识运营": ["客服", "知识运营", "话术"],
    "剪辑 / 后期": ["剪辑", "Premiere", "After Effects", "AE", "达芬奇", "剪映", "调色"],
    "投放 / 增长": ["投放", "增长", "SEO", "SEM", "广告优化"],
}

# 旧 410 统计汇总里的 25 项（顺序一致，用于对照）
STATS25 = list(SKILL_SYNONYMS.keys())[:25]

_LATIN = re.compile(r"[A-Za-z]")


def _pattern(term: str):
    if _LATIN.search(term):
        # 英文/数字词：左右不能紧贴字母数字（C++ 之类不在词表里，无需特殊处理）
        esc = re.escape(term)
        return re.compile(r"(?<![A-Za-z0-9])" + esc + r"(?![A-Za-z0-9])", re.I)
    return re.compile(re.escape(term))


_COMPILED = {name: [(t, _pattern(t)) for t in terms] for name, terms in SKILL_SYNONYMS.items()}


def extract_skills(text: str, limit: int = None) -> List[str]:
    """返回命中的规范技能名，按词表顺序。"""
    out = []
    for name, terms in _COMPILED.items():
        for _term, pat in terms:
            if pat.search(text):
                out.append(name)
                break
    return out[:limit] if limit else out


def skill_sql_like(name: str) -> str:
    return name


# 语言 / 框架 / 工具 / 基础设施：只看这些，得到「具体技术栈」
TECH_STACK_HARD = {
    "Python": ["python"],
    "Java": ["java"],
    "SQL / 数据库": ["sql", "mysql", "postgres", "数据库"],
    "Redis": ["redis"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "Dify / Coze": ["dify", "coze", "扣子"],
    "FAISS": ["faiss"],
    "Milvus": ["milvus"],
    "Chroma": ["chroma"],
    "Qdrant": ["qdrant"],
    "pgvector": ["pgvector"],
    "向量模型 bge / m3e": ["bge", "m3e", "embedding 模型"],
    "重排 rerank": ["rerank", "重排"],
    "MCP": ["mcp"],
    "Function Calling": ["function calling", "function call", "工具调用"],
    "FastAPI / Flask": ["fastapi", "flask"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Linux": ["linux"],
    "Git": ["git"],
    "前端 Vue / React": ["vue", "react"],
    "微调 LoRA / SFT": ["lora", "sft", "微调", "finetune", "fine-tune"],
    "推理部署 vLLM / Ollama / ONNX": ["vllm", "ollama", "onnx", "tensorrt"],
    "多模态模型": ["多模态", "multimodal", "视觉语言", "vlm"],
}

# 能力类关键词：JD 里常见，但不是具体技术名，单独一档展示
TECH_STACK_CAP = {
    "RAG / 检索增强": ["rag", "检索增强", "知识库"],
    "Prompt 工程": ["prompt", "提示词"],
    "Agent 框架": ["agent", "智能体"],
    "工作流编排": ["工作流", "编排", "dify 工作流", "coze 工作流"],
    "模型评测": ["评测", "eval", "benchmark", "badcase"],
    "向量检索": ["向量检索", "向量库", "相似度检索"],
}

TECH_TAGS = {
    "LangChain": {"agent", "rag"},
    "LangGraph": {"agent"},
    "Dify / Coze": {"agent", "workflow"},
    "MCP": {"agent"},
    "Function Calling": {"agent"},
    "Agent 框架": {"agent"},
    "工作流编排": {"agent", "workflow"},
    "RAG / 检索增强": {"rag"},
    "向量检索": {"rag"},
    "FAISS": {"rag"},
    "Milvus": {"rag"},
    "Chroma": {"rag"},
    "Qdrant": {"rag"},
    "pgvector": {"rag"},
    "向量模型 bge / m3e": {"rag"},
    "重排 rerank": {"rag"},
    "Prompt 工程": {"prompt", "eval"},
    "模型评测": {"eval"},
    "多模态模型": {"multimodal"},
    "Python": {"backend", "data"},
    "Java": {"backend"},
    "SQL / 数据库": {"backend", "data"},
    "Redis": {"backend"},
    "FastAPI / Flask": {"backend"},
    "Docker": {"deploy"},
    "Kubernetes": {"deploy"},
    "Linux": {"deploy"},
    "Git": {"dev"},
    "前端 Vue / React": {"frontend"},
    "微调 LoRA / SFT": {"finetune"},
    "推理部署 vLLM / Ollama / ONNX": {"deploy", "finetune"},
}

TECH_CORE = {
    "LangChain": 1.0, "LangGraph": 0.95, "Dify / Coze": 0.95, "MCP": 0.9,
    "Function Calling": 0.85, "FAISS": 0.9, "Milvus": 0.9, "Chroma": 0.85,
    "Qdrant": 0.85, "pgvector": 0.85, "向量模型 bge / m3e": 0.85, "重排 rerank": 0.8,
    "Prompt 工程": 0.7, "Agent 框架": 0.5, "工作流编排": 0.5, "模型评测": 0.6,
    "多模态模型": 0.6, "RAG / 检索增强": 0.55, "向量检索": 0.55,
    "Python": 0.9, "Java": 0.85, "SQL / 数据库": 0.85, "Redis": 0.8,
    "FastAPI / Flask": 0.85, "Docker": 0.9, "Kubernetes": 0.8, "Linux": 0.8,
    "Git": 0.75, "前端 Vue / React": 0.7, "微调 LoRA / SFT": 0.75,
    "推理部署 vLLM / Ollama / ONNX": 0.85,
}
