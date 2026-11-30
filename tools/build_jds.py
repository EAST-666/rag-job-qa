# -*- coding: utf-8 -*-
"""从 W2 岗位 JD 汇编（9 个 txt）重建结构化语料。

背景：原 410 条语料的 corpus_v3.json 随 DSH 安装目录更新被删除（全盘不可恢复）。
W2 的 9 个 txt 是同一批语料的汇编，但 01–04 被截断在每个文件 45 条，
实存 230 条。本脚本把它们解析成 jds.jsonl（结构化字段 + 技能标签）和
corpus_230.json（给 ragjob.corpus.load_corpus 复用），并输出 build_meta.json
记录条数、去重、过滤、耗时，方便报告里如实交代口径。

用法：
    python tools/build_jds.py
    python tools/build_jds.py --src-dir "D:\\bangong\\job-hunting\\W2\\01_知识库文档"
"""
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragjob.skills import extract_skills  # noqa: E402

DEFAULT_SRC = ROOT.parent / "W2" / "01_知识库文档"
CITY_NAMES = [
    "杭州", "上海", "北京", "深圳", "广州", "南京", "苏州", "成都", "武汉", "西安",
    "合肥", "无锡", "宁波", "厦门", "长沙", "郑州", "青岛", "天津", "重庆", "大连",
    "珠海", "东莞", "佛山", "济南", "福州", "南昌", "昆明", "贵阳", "石家庄", "太原",
    "沈阳", "长春", "哈尔滨", "温州", "嘉兴", "绍兴", "湖州", "金华", "台州", "衢州",
    "丽水", "舟山", "常州", "南通", "扬州", "徐州", "烟台", "潍坊", "泉州", "珠海",
]
EDU_ORDER = ["博士", "硕士", "本科", "大专", "高中", "中专", "不限"]
JOB_TYPE_RE = re.compile(r"(非\s*Coding|要写代码)\s*[（(]?型\s*([AB])", re.I)
CUT_MARKERS = ["投递要求：", "window.__NUXT__", "\n举报", "公司简介"]


def split_blocks(text: str) -> List[Tuple[str, str]]:
    """按 '## N. 标题' 切块，返回 [(header_line, block_text)]。"""
    blocks, cur_header, cur_lines = [], None, []
    for line in text.splitlines():
        m = re.match(r"^##\s+\d+\.\s*(.*)$", line)
        if m:
            if cur_header is not None:
                blocks.append((cur_header, "\n".join(cur_lines)))
            cur_header, cur_lines = line, []
        else:
            if cur_header is not None:
                cur_lines.append(line)
    if cur_header is not None:
        blocks.append((cur_header, "\n".join(cur_lines)))
    return blocks


def parse_meta(block: str) -> Dict[str, str]:
    out = {}
    m = re.search(r"^公司：(.*?)\s*[｜|]\s*来源：(.*?)\s*[｜|]\s*类型：(.*)$", block, re.M)
    if m:
        out["company"] = m.group(1).strip()
        out["source"] = m.group(2).strip()
        out["type_text"] = m.group(3).strip()
    else:
        m = re.search(r"公司：([^\n｜|]+)", block)
        if m:
            out["company"] = m.group(1).strip()
    return out


def parse_salary(text: str) -> Tuple[Optional[float], Optional[float], str]:
    """统一换算成 万元/月。元/天按 21.75 天/月折算；元/月除以 10000。"""
    if not text:
        return None, None, ""
    raw = text.strip()
    if "面议" in raw:
        return None, None, "面议"
    # 万/月 或 万/年
    m = re.search(r"(\d+(?:\.\d+)?)\s*[-~—]\s*(\d+(?:\.\d+)?)\s*万", raw)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        unit = "万/年" if "年" in raw and "月" not in raw else "万/月"
        if unit == "万/年":
            lo, hi = lo / 12, hi / 12
        return lo, hi, raw
    # K/月（BOSS 直聘常见：10-15K·14薪）
    m = re.search(r"(\d+(?:\.\d+)?)\s*[-~—]\s*(\d+(?:\.\d+)?)\s*[Kk]", raw)
    if m:
        return float(m.group(1)) / 10, float(m.group(2)) / 10, raw
    # 元/月
    m = re.search(r"(\d+)\s*[-~—]\s*(\d+)\s*元\s*/\s*月", raw)
    if m:
        return float(m.group(1)) / 10000, float(m.group(2)) / 10000, raw
    # 元/天
    m = re.search(r"(\d+)\s*[-~—]\s*(\d+)\s*元\s*/\s*天", raw)
    if m:
        return float(m.group(1)) * 21.75 / 10000, float(m.group(2)) * 21.75 / 10000, raw
    # 单个数字：5000元/月、200元/天
    m = re.search(r"(\d+)\s*元\s*/\s*月", raw)
    if m:
        return float(m.group(1)) / 10000, float(m.group(1)) / 10000, raw
    m = re.search(r"(\d+)\s*元\s*/\s*天", raw)
    if m:
        v = float(m.group(1)) * 21.75 / 10000
        return v, v, raw
    return None, None, raw


def parse_education(text: str) -> str:
    for e in EDU_ORDER:
        if e in text:
            return "不限" if e == "不限" else e
    return ""


def parse_experience(text: str) -> Tuple[Optional[int], Optional[int], str]:
    if not text:
        return None, None, ""
    raw = text.strip()
    if "无需经验" in raw or "经验不限" in raw or "不限" in raw or "在校" in raw or "应届" in raw:
        return 0, None, raw
    m = re.search(r"(\d+)\s*[-~—]\s*(\d+)\s*年", raw)
    if m:
        return int(m.group(1)), int(m.group(2)), raw
    m = re.search(r"(\d+)\s*年(?:及)?以上", raw)
    if m:
        return int(m.group(1)), None, raw
    m = re.search(r"(\d+)\s*年以内", raw)
    if m:
        return 0, int(m.group(1)), raw
    return None, None, raw


EDU_BODY_RE = re.compile(r"(博士|硕士|本科|大专|高中|中专)\s*(?:学历|及以上|以上|在读|应届|毕业)")


def parse_education_body(text: str) -> str:
    m = EDU_BODY_RE.search(text)
    return m.group(1) if m else ""


CITY_MARK_RE = re.compile(r"(?:工作地点|工作城市|地点|地址|城市)\s*[:：]\s*([^\n。；，]{0,60})")


def parse_city_marker(block: str) -> Tuple[str, str]:
    """只认显式地点标记，避免把公司地址/页脚（如实习僧运营方在成都）误当岗位城市。"""
    for m in CITY_MARK_RE.finditer(block):
        city, district = parse_city(m.group(1))
        if city:
            return city, district
    return "", ""


def parse_city(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""
    first = re.split(r"[·\-—/（(]", text.strip())[0].strip()
    for c in CITY_NAMES:
        if c in first:
            district = text.strip()[text.strip().find(c) + len(c):].lstrip("·-—/ ")
            return c, district
    for c in CITY_NAMES:
        if c in text:
            return c, ""
    return "", ""


def split_header_line(block: str) -> Dict[str, str]:
    """解析『岗位：title；公司：X；城市·区；薪资；学历；经验。职位描述：...』。"""
    m = re.search(r"^岗位：(.*)$", block, re.M)
    if not m:
        return {}
    rest = m.group(1)
    if "；公司：" not in rest:
        return {}
    head, tail = rest.split("；公司：", 1)
    body = ""
    if "。职位描述：" in tail:
        tail, body = tail.split("。职位描述：", 1)
    elif "职位描述：" in tail:
        tail, body = tail.split("职位描述：", 1)
    parts = [p.strip() for p in tail.split("；") if p.strip()]
    info = {"title": head.strip(), "body": body.strip()}
    if parts:
        info["company"] = parts[0]
    loc = next((p for p in parts[1:] if "·" in p or any(c in p for c in CITY_NAMES)), "")
    salary = next((p for p in parts[1:] if re.search(r"万|元\s*/\s*[天月]|面议", p)), "")
    edu = next((p for p in parts[1:] if parse_education(p)), "")
    exp = next((p for p in parts[1:] if re.search(r"年|经验|应届|在校", p) and p not in (edu,)), "")
    info.update({"loc": loc, "salary_text": salary, "education_text": edu,
                 "experience_text": exp})
    return info


def cut_tail(text: str) -> str:
    cut = len(text)
    for marker in CUT_MARKERS:
        i = text.find(marker)
        if i >= 0:
            cut = min(cut, i)
    return text[:cut].strip()


def normalize_source(s: str) -> str:
    s = (s or "").strip()
    if s.upper().startswith("BOSS"):
        return "BOSS截图"
    return s or "未标注"


def build(src_dir: Path) -> Tuple[List[Dict], Dict]:
    t0 = time.perf_counter()
    files = sorted(src_dir.glob("[0-9][0-9]_*.txt"))
    files = [f for f in files if not f.name.startswith("10_")]
    raw_blocks, records, drops = 0, [], {"empty": 0, "short": 0, "no_title": 0}
    per_file = {}
    for f in files:
        text = f.read_text(encoding="utf-8")
        blocks = split_blocks(text)
        per_file[f.name] = len(blocks)
        for header, block in blocks:
            raw_blocks += 1
            title = re.sub(r"^##\s+\d+\.\s*", "", header).strip()
            meta = parse_meta(block)
            info = split_header_line(block)
            if info.get("title"):
                title = info["title"]

            # 正文：优先取『职位描述：』之后，否则取 meta 行之后
            if info.get("body"):
                body = info["body"]
            else:
                m = re.search(r"职位描述：([\s\S]*)", block)
                if m:
                    body = m.group(1)
                else:
                    body = "\n".join(block.splitlines()[1:])
            body = cut_tail(re.sub(r"\s+", " ", body)).strip()
            body = re.sub(r"^(职位描述|岗位描述)\s*[:：]?\s*", "", body)

            company = info.get("company") or meta.get("company") or "未标注"
            source = normalize_source(meta.get("source", ""))
            type_text = meta.get("type_text", "")
            tm = JOB_TYPE_RE.search(type_text)
            job_type = tm.group(2).upper() if tm else ""
            is_intern = bool(re.search(r"实习", title)) or ("实习" in type_text)

            loc = info.get("loc", "")
            city, district = parse_city(loc)
            if not city:
                city, district = parse_city(title)
            if not city:
                # 实习僧块没有地点字段，只认显式「工作地点/地址」标记
                city, district = parse_city_marker(cut_tail(block))
            salary_text = info.get("salary_text", "")
            if not salary_text:
                m = re.search(r"\d+(?:\.\d+)?\s*[-~—]\s*\d+(?:\.\d+)?\s*万[^\s；。]*"
                              r"|\d+\s*[-~—]\s*\d+\s*元\s*/\s*[天月]", body[:300])
                salary_text = m.group(0) if m else ""
            lo, hi, salary_raw = parse_salary(salary_text)
            if lo is not None and hi is not None and lo > hi:
                lo, hi = hi, lo
            if hi is not None and hi > 100:  # 明显是年薪（如 50-100W），折成月
                lo, hi = (lo or 0) / 12, hi / 12
                salary_raw += "（按年薪折算）"

            edu_text = info.get("education_text", "")
            if not edu_text:
                edu_text = next((p for p in [title, body[:80]] if parse_education(p)), "")
            if not edu_text:
                edu_text = parse_education_body(block)
            education = parse_education(edu_text)
            exp_text = info.get("experience_text", "")
            exp_min, exp_max, exp_raw = parse_experience(exp_text)

            if not title:
                drops["no_title"] += 1
                continue
            if not body:
                drops["empty"] += 1
                continue
            if len(body) < 80:
                drops["short"] += 1
                continue

            full = " ".join([title, company, body])
            records.append({
                "dataset": "w2_230",
                "source_file": f.name,
                "title": title,
                "company": company,
                "source": source,
                "job_type": job_type,
                "is_intern": is_intern,
                "city": city or "未标注",
                "district": district,
                "salary_text": salary_raw or salary_text,
                "salary_min": round(lo, 3) if lo is not None else None,
                "salary_max": round(hi, 3) if hi is not None else None,
                "salary_unit": "万/月",
                "education": education or "未写",
                "experience_min": exp_min,
                "experience_max": exp_max,
                "experience_text": exp_raw,
                "skills": extract_skills(full),
                "text": body,
                "raw_len": len(body),
            })

    # 去重：同一 (company, title) 只留正文最长的一条
    best = {}
    for r in records:
        key = (r["company"].strip(), r["title"].strip())
        if key not in best or len(r["text"]) > len(best[key]["text"]):
            best[key] = r
    deduped = list(best.values())
    dup_removed = len(records) - len(deduped)

    meta = {
        "src_dir": str(src_dir),
        "files": per_file,
        "raw_blocks": raw_blocks,
        "kept": len(deduped),
        "drops": drops,
        "dup_removed": dup_removed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fields": list(deduped[0].keys()) if deduped else [],
        "salary_unit_note": "salary_min/max 统一为万元/月；元/天按 21.75 天/月折算；>100 视为年薪并除以 12",
        "filter_note": "空正文/短于 80 字丢弃；同 company+title 去重保留正文最长者；技能按 ragjob/skills.py 词表匹配",
    }
    return deduped, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(ROOT / "data" / "jds.jsonl"))
    ap.add_argument("--corpus-out", default=str(ROOT / "data" / "corpus_230.json"))
    ap.add_argument("--meta-out", default=str(ROOT / "data" / "build_meta.json"))
    args = ap.parse_args()

    records, meta = build(Path(args.src_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    corpus = {"jobs": [{"title": r["title"], "company": r["company"], "src": r["source"],
                        "text": r["text"]} for r in records]}
    Path(args.corpus_out).write_text(json.dumps(corpus, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    meta["out"] = str(out)
    meta["corpus_out"] = args.corpus_out
    Path(args.meta_out).write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
