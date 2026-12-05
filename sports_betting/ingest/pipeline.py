"""fetch -> archive raw -> log -> parse/load. Every source goes through this one path."""

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from sports_betting.common.timeutil import utcnow
from sports_betting.db.models import FetchLog
from sports_betting.db.session import session_scope
from sports_betting.ingest.http import HttpClient
from sports_betting.ingest.raw_store import RawStore

log = logging.getLogger(__name__)


@dataclass
class Fetched:
    fetch_id: int
    source: str
    endpoint: str
    fetched_at: datetime
    ctx: dict[str, Any]
    data: Any


class FetchError(Exception):
    def __init__(self, url: str, status: int):
        super().__init__(f"GET {url} -> {status}")
        self.status = status


Handler = Callable[[Session, Fetched], dict[str, Any]]


@dataclass
class _Registered:
    fn: Handler
    version: int


HANDLERS: dict[tuple[str, str], _Registered] = {}


def handler(source: str, endpoint: str, version: int = 1):
    """Register the parse+load function for a (source, endpoint). Bump version when parsing changes."""

    def deco(fn: Handler) -> Handler:
        HANDLERS[(source, endpoint)] = _Registered(fn, version)
        return fn

    return deco


@dataclass
class Pipeline:
    http: HttpClient
    store: RawStore
    sessions: sessionmaker[Session]
    stats: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def fetch(
        self,
        source: str,
        endpoint: str,
        url: str,
        query: dict | None = None,
        ctx: dict | None = None,
        ok_statuses: frozenset[int] = frozenset({200}),
    ) -> Fetched | None:
        """GET and archive. Returns None for statuses in ok_statuses other than 200 (e.g. 404 = no data)."""
        fetched_at = utcnow()
        t0 = time.monotonic()
        resp = self.http.get(url, params=query)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        fetched = self.record(source, endpoint, str(resp.request.url), query, ctx, resp.status_code,
                              resp.content, fetched_at, elapsed_ms)
        if resp.status_code != 200 and resp.status_code not in ok_statuses:
            raise FetchError(url, resp.status_code)
        return fetched

    def record(
        self,
        source: str,
        endpoint: str,
        url: str,
        query: dict | None,
        ctx: dict | None,
        status: int,
        body: bytes,
        fetched_at: datetime,
        elapsed_ms: int,
    ) -> Fetched | None:
        """Archive + log a response. Also used for payloads fetched by third-party clients (nba_api)."""
        path, digest = self.store.write(source, endpoint, fetched_at, body) if body else (None, None)
        with session_scope(self.sessions) as s:
            row = FetchLog(
                source=source,
                endpoint=endpoint,
                url=url,
                query=query or {},
                ctx=ctx or {},
                status=status,
                fetched_at=fetched_at,
                elapsed_ms=elapsed_ms,
                n_bytes=len(body),
                content_hash=digest,
                storage_path=path,
                parse_status="pending" if status == 200 else "none",
            )
            s.add(row)
            s.flush()
            fetch_id = row.id
        self._count(f"http_{status}")
        if status != 200:
            return None
        return Fetched(fetch_id, source, endpoint, fetched_at, ctx or {}, json.loads(body))

    def process(self, fetched: Fetched) -> dict[str, Any]:
        """Run the registered handler in its own transaction and record parse status."""
        reg = HANDLERS[(fetched.source, fetched.endpoint)]
        try:
            with session_scope(self.sessions) as s:
                result = reg.fn(s, fetched) or {}
                s.execute(
                    update(FetchLog)
                    .where(FetchLog.id == fetched.fetch_id)
                    .values(parse_status="ok", parse_error=None, parser_version=reg.version)
                )
        except Exception as e:
            log.exception("parse failed: %s/%s fetch_id=%s", fetched.source, fetched.endpoint, fetched.fetch_id)
            with session_scope(self.sessions) as s:
                s.execute(
                    update(FetchLog)
                    .where(FetchLog.id == fetched.fetch_id)
                    .values(parse_status="error", parse_error=repr(e)[:2000], parser_version=reg.version)
                )
            self._count("parse_errors")
            return {}
        for k, v in result.items():
            if isinstance(v, int):
                self._count(f"{fetched.source}.{fetched.endpoint}.{k}", v)
        return result

    def fetch_and_process(self, *args, **kwargs) -> tuple[Fetched | None, dict[str, Any]]:
        fetched = self.fetch(*args, **kwargs)
        return fetched, (self.process(fetched) if fetched else {})

    def replay(self, source: str, endpoint: str, only_failed: bool = True) -> int:
        """Re-run handlers from the raw archive (no network), oldest first."""
        with session_scope(self.sessions) as s:
            q = select(FetchLog).where(
                FetchLog.source == source,
                FetchLog.endpoint == endpoint,
                FetchLog.status == 200,
                FetchLog.storage_path.is_not(None),
            )
            if only_failed:
                q = q.where(FetchLog.parse_status.in_(("pending", "error")))
            rows = list(s.scalars(q.order_by(FetchLog.fetched_at)))
        for r in rows:
            data = json.loads(self.store.read(r.storage_path))
            self.process(Fetched(r.id, r.source, r.endpoint, r.fetched_at, r.ctx, data))
        return len(rows)

    def prune_raw(self, retention_days: dict[str, int], now: datetime) -> int:
        """Delete archived payloads older than their endpoint's retention. The fetch_log row stays
        (storage_path set to NULL) as the audit trail. Only successfully parsed fetches are pruned."""
        n = 0
        for key, days in retention_days.items():
            source, endpoint = key.split("/", 1)
            with session_scope(self.sessions) as s:
                rows = s.scalars(select(FetchLog).where(
                    FetchLog.source == source,
                    FetchLog.endpoint == endpoint,
                    FetchLog.storage_path.is_not(None),
                    FetchLog.parse_status == "ok",
                    FetchLog.fetched_at < now - timedelta(days=days),
                )).all()
                for r in rows:
                    self.store.delete(r.storage_path)
                    r.storage_path = None
                n += len(rows)
        self._count("raw_pruned", n)
        return n

    def _count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.stats[key] = self.stats.get(key, 0) + n
