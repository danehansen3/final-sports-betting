"""Fetch audit log and job runs. Every HTTP response we receive is archived and indexed here."""

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Index, Integer, SmallInteger, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from sports_betting.db.models.base import Base


class FetchLog(Base):
    __tablename__ = "fetch_log"
    __table_args__ = (
        Index("ix_fetch_log_source_endpoint_fetched_at", "source", "endpoint", "fetched_at"),
        {"schema": "raw"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source: Mapped[str] = mapped_column(String(32))
    endpoint: Mapped[str] = mapped_column(String(64))
    url: Mapped[str] = mapped_column(Text)
    query: Mapped[dict] = mapped_column(JSONB, default=dict)
    # Caller context the parser needs (league, event id, ...), so replays need no network.
    ctx: Mapped[dict] = mapped_column(JSONB, default=dict)
    status: Mapped[int] = mapped_column(SmallInteger)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    elapsed_ms: Mapped[int] = mapped_column(Integer)
    n_bytes: Mapped[int | None] = mapped_column(Integer)
    content_hash: Mapped[str | None] = mapped_column(String(64))
    storage_path: Mapped[str | None] = mapped_column(Text)
    parse_status: Mapped[str] = mapped_column(String(16), default="pending")  # pending|ok|error|none
    parse_error: Mapped[str | None] = mapped_column(Text)
    parser_version: Mapped[int | None] = mapped_column(SmallInteger)


class JobRun(Base):
    __tablename__ = "job_run"
    __table_args__ = (Index("ix_job_run_job_started_at", "job", "started_at"), {"schema": "raw"})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    job: Mapped[str] = mapped_column(String(32))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(16))  # running|ok|partial|error
    stats: Mapped[dict] = mapped_column(JSONB, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
