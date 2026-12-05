import json
import os
from datetime import datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from sports_betting.common.config import ROOT
from sports_betting.db.models import SCHEMAS, FetchLog
from sports_betting.db.session import make_session_factory
from sports_betting.ingest.pipeline import Fetched

FIXTURES = Path(__file__).parent / "fixtures"
TEST_DB_URL = os.environ.get(
    "SB_TEST_DATABASE_URL", "postgresql+psycopg://sb:sb@localhost:5442/sports_betting_test"
)


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(scope="session")
def engine():
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "sports_betting/db/migrations"))
    cfg.attributes["url"] = TEST_DB_URL
    command.upgrade(cfg, "head")
    eng = create_engine(TEST_DB_URL)
    yield eng
    eng.dispose()


@pytest.fixture
def sessions(engine):
    with engine.begin() as conn:
        tables = conn.execute(
            text("SELECT schemaname || '.' || tablename FROM pg_tables WHERE schemaname = ANY(:s)"),
            {"s": list(SCHEMAS)},
        ).scalars().all()
        conn.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))
    return make_session_factory(engine)


@pytest.fixture
def session(sessions):
    s = sessions()
    yield s
    s.rollback()
    s.close()


@pytest.fixture
def make_fetched(session):
    """Build a Fetched (with its fetch_log row) as if the payload had just been downloaded."""

    def _make(source: str, endpoint: str, data, ctx: dict, fetched_at: datetime) -> Fetched:
        row = FetchLog(source=source, endpoint=endpoint, url="fixture", query={}, ctx=ctx, status=200,
                       fetched_at=fetched_at, elapsed_ms=0, parse_status="pending")
        session.add(row)
        session.flush()
        return Fetched(row.id, source, endpoint, fetched_at, ctx, data)

    return _make
