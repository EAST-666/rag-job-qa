# -*- coding: utf-8 -*-
"""SQL 字段索引层：把 JD 的结构化字段与技能标签落成关系表。

设计要点：
- 只用 SQLAlchemy 通用类型与语法，SQLite / MySQL 都能跑（没有 ON CONFLICT、JSON1、
  PRAGMA 之类方言写法）；
- 技能用 job_skills 子表，而不是把 JSON 塞进一个 text 字段——这样技能计数是
  COUNT(DISTINCT job_id) 走索引，不会出现「Java 命中 JavaScript」的子串误判；
- dataset 字段区分语料：w2_230（W2 汇编实存 229 条，评测主口径）与
  boss_1205（BOSS 直聘抓取样本，仅 SQL 大样本演示）。
"""
import os
from contextlib import contextmanager

from sqlalchemy import (Boolean, Column, DateTime, Float, ForeignKey, Index, Integer,
                        String, Text, UniqueConstraint, create_engine, func)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from . import config

Base = declarative_base()


class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset = Column(String(32), nullable=False, index=True)
    source_file = Column(String(255), default="")
    title = Column(String(255), nullable=False)
    company = Column(String(255), default="", index=True)
    source = Column(String(32), default="", index=True)
    job_type = Column(String(1), default="", index=True)      # A / B / 空
    is_intern = Column(Boolean, default=False, index=True)
    city = Column(String(32), default="", index=True)
    district = Column(String(64), default="")
    salary_text = Column(String(64), default="")
    salary_min = Column(Float, nullable=True, index=True)      # 万元/月
    salary_max = Column(Float, nullable=True)
    salary_unit = Column(String(16), default="万/月")
    education = Column(String(16), default="", index=True)
    experience_min = Column(Integer, nullable=True, index=True)
    experience_max = Column(Integer, nullable=True)
    experience_text = Column(String(64), default="")
    text = Column(Text, default="")
    raw_len = Column(Integer, default=0)

    skills = relationship("JobSkill", back_populates="job", cascade="all, delete-orphan",
                          passive_deletes=True)


class JobSkill(Base):
    __tablename__ = "job_skills"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(Integer, ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset = Column(String(32), nullable=False, index=True)
    skill = Column(String(64), nullable=False, index=True)

    job = relationship("Job", back_populates="skills")

    __table_args__ = (
        UniqueConstraint("job_id", "skill", name="uq_job_skill"),
        Index("ix_skill_dataset", "dataset", "skill"),
    )


_engine = None
_Session = None


def _register_sqlite_regexp(dbapi_conn, _record):
    """SQLite 默认没有 REGEXP；注册一个，保证「SQL/Java」这类英文词按词边界统计，
    MySQL 则走原生 REGEXP（lower(text) REGEXP '...'），两边语义一致。"""
    import re
    import sqlite3
    if isinstance(dbapi_conn, sqlite3.Connection):
        dbapi_conn.create_function(
            "regexp", 2, lambda pattern, value: 1 if re.search(pattern, value or "", re.I) else 0)


from sqlalchemy import event  # noqa: E402

event.listen(__import__("sqlalchemy").engine.Engine, "connect", _register_sqlite_regexp)


def get_engine(url: str = None, echo: bool = False):
    global _engine
    if _engine is None or url:
        _url = url or config.DATABASE_URL
        kwargs = {"echo": echo, "future": True}
        if _url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        _engine = create_engine(_url, **kwargs)
    return _engine


def get_session(url: str = None):
    global _Session
    if _Session is None or url:
        _Session = sessionmaker(bind=get_engine(url), expire_on_commit=False, future=True)
    return _Session()


def init_db(url: str = None, drop: bool = False):
    engine = get_engine(url)
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(url: str = None):
    s = get_session(url)
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def db_url() -> str:
    return os.getenv("DATABASE_URL", config.DATABASE_URL)


def table_counts(url: str = None):
    from sqlalchemy import text as sql_text
    with session_scope(url) as s:
        jobs = s.query(func.count(Job.id)).scalar() or 0
        skills = s.query(func.count(JobSkill.id)).scalar() or 0
        rows = s.execute(sql_text("SELECT dataset, COUNT(*) FROM jobs GROUP BY dataset")).fetchall()
    return {"jobs": jobs, "job_skills": skills,
            "by_dataset": {r[0]: r[1] for r in rows}}
