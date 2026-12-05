import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from zlib import crc32

from sqlalchemy import text, update

from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import utcnow
from sports_betting.db.models import JobRun
from sports_betting.db.session import get_engine, make_session_factory, session_scope
from sports_betting.ingest.http import HttpClient
from sports_betting.ingest.pipeline import Pipeline

# Importing registers the handlers.
from sports_betting.ingest.sources.espn import handlers as _espn  # noqa: F401
from sports_betting.ingest.sources.kalshi import handlers as _kalshi  # noqa: F401
from sports_betting.ingest.sources.nba_stats import handlers as _nba_stats  # noqa: F401
from sports_betting.ingest.sources.polymarket import handlers as _polymarket  # noqa: F401

log = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:
    from sports_betting.ingest.raw_store import RawStore

    st = get_settings()
    http = HttpClient(st.user_agent, st.http_timeout, st.host_min_interval)
    return Pipeline(http=http, store=RawStore(st.raw_dir), sessions=make_session_factory())


class JobLocked(Exception):
    pass


@contextmanager
def job_run(name: str, pipeline: Pipeline) -> Iterator[int]:
    """Single-instance guard (Postgres advisory lock) plus a raw.job_run audit row."""
    with get_engine().connect() as lock_conn:
        if not lock_conn.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": crc32(name.encode())}):
            raise JobLocked(name)
        with session_scope(pipeline.sessions) as s:
            run = JobRun(job=name, started_at=utcnow(), status="running", stats={})
            s.add(run)
            s.flush()
            run_id = run.id
        status, error = "ok", None
        try:
            yield run_id
            if pipeline.stats.get("parse_errors") or pipeline.stats.get("step_errors"):
                status = "partial"
        except Exception as e:
            status, error = "error", repr(e)[:2000]
            raise
        finally:
            with session_scope(pipeline.sessions) as s:
                s.execute(update(JobRun).where(JobRun.id == run_id).values(
                    finished_at=utcnow(), status=status, stats=pipeline.stats, error=error))
            lock_conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": crc32(name.encode())})
            log.info("%s finished: %s %s", name, status, pipeline.stats)


def step(pipeline: Pipeline, label: str, fn: Callable[[], object]) -> None:
    """Run one unit of work; log and count failures instead of aborting the whole job."""
    try:
        fn()
    except Exception:
        log.exception("step failed: %s", label)
        pipeline.stats["step_errors"] = pipeline.stats.get("step_errors", 0) + 1
        pipeline.stats.setdefault("failed_steps", []).append(label)
