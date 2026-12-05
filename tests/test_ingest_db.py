"""End-to-end loading of real (fixture) payloads into a test database."""

import copy
import json
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import func, select

from sports_betting.db.models import (
    BookOddsSnapshot,
    ExchangeMarket,
    ExchangeQuoteSnapshot,
    FetchLog,
    Game,
    InjurySnapshot,
    PropSnapshot,
    Team,
)
from sports_betting.ingest.http import HttpClient
from sports_betting.ingest.pipeline import Pipeline
from sports_betting.ingest.raw_store import RawStore
from sports_betting.ingest.resolve.ids import lookup
from sports_betting.ingest.resolve.nba import seed_nba
from sports_betting.ingest.sources.espn import handlers as espn
from sports_betting.ingest.sources.kalshi import handlers as kalshi
from tests.conftest import load_fixture

NBA = {"sport": "basketball", "league": "nba"}
T0 = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
EVENT = "401909452"


def count(session, model, *where) -> int:
    return session.scalar(select(func.count()).select_from(model).where(*where))


def load_base(session, make_fetched):
    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20261205.json"), NBA, T0))
    for tid in ("8", "2"):
        espn.load_roster(session, make_fetched("espn", "roster", load_fixture(f"espn_roster_{tid}.json"),
                                               {**NBA, "espn_team_id": tid}, T0))


def test_scoreboard_creates_games(session, make_fetched):
    load_base(session, make_fetched)
    gid = lookup(session, "game", "espn", EVENT)
    g = session.get(Game, gid)
    assert session.get(Team, g.home_team_id).abbr == "DET"
    assert session.get(Team, g.away_team_id).abbr == "BOS"
    # reloading updates in place
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20261205.json"), NBA, T0))
    assert count(session, Game) == len(load_fixture("espn_scoreboard_20261205.json")["events"])


def test_props_change_detection_and_tombstones(session, make_fetched):
    load_base(session, make_fetched)
    ctx = {**NBA, "event_id": EVENT}
    data = load_fixture("espn_props_401909452.json")
    r1 = espn.load_prop_bets(session, make_fetched("espn", "prop_bets", data, ctx, T0))
    assert r1["inserted"] == 881
    resolved = count(session, PropSnapshot, PropSnapshot.player_id.is_not(None), PropSnapshot.subject_key.like("athlete:%"))
    athletes = count(session, PropSnapshot, PropSnapshot.subject_key.like("athlete:%"))
    assert resolved / athletes >= 0.98

    r2 = espn.load_prop_bets(session, make_fetched("espn", "prop_bets", data, ctx, T0 + timedelta(minutes=30)))
    assert r2["inserted"] == 0 and r2["tombstoned"] == 0

    changed = copy.deepcopy(data)
    changed["items"][0]["odds"]["american"]["value"] = "+150"
    del changed["items"][-1]
    r3 = espn.load_prop_bets(session, make_fetched("espn", "prop_bets", changed, ctx, T0 + timedelta(minutes=60)))
    assert r3["inserted"] == 1
    assert r3["tombstoned"] >= 1
    assert count(session, PropSnapshot, PropSnapshot.price_american.is_(None)) == r3["tombstoned"]


def test_odds(session, make_fetched):
    load_base(session, make_fetched)
    r = espn.load_odds(session, make_fetched("espn", "odds", load_fixture("espn_odds_401909452.json"),
                                             {**NBA, "event_id": EVENT}, T0))
    assert r["inserted"] > 0
    gid = lookup(session, "game", "espn", EVENT)
    assert count(session, BookOddsSnapshot, BookOddsSnapshot.game_id == gid, BookOddsSnapshot.market == "ml") >= 2


def test_injuries_removal_tombstone(session, make_fetched):
    seed_nba(session)
    data = load_fixture("espn_injuries.json")
    r1 = espn.load_injuries(session, make_fetched("espn", "injuries", data, NBA, T0))
    n = r1["inserted"]
    assert n == sum(len(t["injuries"]) for t in data["injuries"])
    fewer = copy.deepcopy(data)
    fewer["injuries"][0]["injuries"].pop(0)
    r2 = espn.load_injuries(session, make_fetched("espn", "injuries", fewer, NBA, T0 + timedelta(minutes=30)))
    assert (r2["inserted"], r2["tombstoned"]) == (0, 1)
    assert count(session, InjurySnapshot, InjurySnapshot.status.is_(None)) == 1


def test_kalshi_matching(session, make_fetched):
    load_base(session, make_fetched)
    gid = lookup(session, "game", "espn", EVENT)
    g = kalshi.load_events(session, make_fetched("kalshi", "events", load_fixture("kalshi_events_KXNBAGAME.json"),
                                                 {**NBA, "series_ticker": "KXNBAGAME", "market_kind": "game_winner"}, T0))
    assert g["unmatched_game_events"] == 0
    winners = session.scalars(select(ExchangeMarket).where(ExchangeMarket.market_kind == "game_winner")).all()
    assert {m.game_id for m in winners} == {gid}
    assert all(m.team_id for m in winners)

    p = kalshi.load_events(session, make_fetched("kalshi", "events", load_fixture("kalshi_events_KXNBAPTS.json"),
                                                 {**NBA, "series_ticker": "KXNBAPTS", "market_kind": "player_pts"}, T0))
    assert p["unmatched_game_events"] == 0
    assert p["unmatched_player_markets"] / p["markets"] <= 0.05
    assert count(session, ExchangeQuoteSnapshot) == g["quotes_inserted"] + p["quotes_inserted"]

    # unchanged quotes are not re-inserted
    again = kalshi.load_events(session, make_fetched("kalshi", "events", load_fixture("kalshi_events_KXNBAGAME.json"),
                                                     {**NBA, "series_ticker": "KXNBAGAME", "market_kind": "game_winner"},
                                                     T0 + timedelta(minutes=10)))
    assert again["quotes_inserted"] == 0


def test_pipeline_fetch_archive_replay(sessions, tmp_path):
    payload = load_fixture("espn_injuries.json")
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=json.dumps(payload).encode()))
    p = Pipeline(HttpClient("test", default_min_interval=0, transport=transport), RawStore(tmp_path), sessions)
    with sessions() as s:
        seed_nba(s)
        s.commit()

    f, result = p.fetch_and_process("espn", "injuries", "https://example.test/injuries", ctx=NBA)
    assert result["inserted"] > 0
    with sessions() as s:
        log = s.get(FetchLog, f.fetch_id)
        assert log.parse_status == "ok" and (tmp_path / log.storage_path).exists()
        log.parse_status = "error"
        s.commit()
    assert p.replay("espn", "injuries") == 1
    with sessions() as s:
        assert s.get(FetchLog, f.fetch_id).parse_status == "ok"


def test_prune_raw_keeps_snapshot_sources(sessions, tmp_path):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b'{"events": []}'))
    p = Pipeline(HttpClient("test", default_min_interval=0, transport=transport), RawStore(tmp_path), sessions)
    with sessions() as s:
        seed_nba(s)
        s.commit()
    board, _ = p.fetch_and_process("espn", "scoreboard", "https://example.test/sb", ctx=NBA)
    props = p.fetch("espn", "prop_bets", "https://example.test/props", ctx=NBA)

    later = board.fetched_at + timedelta(days=31)
    assert p.prune_raw({"espn/scoreboard": 30}, later) == 1
    with sessions() as s:
        pruned, kept = s.get(FetchLog, board.fetch_id), s.get(FetchLog, props.fetch_id)
        assert pruned.storage_path is None  # audit row survives, file is gone
        assert kept.storage_path and (tmp_path / kept.storage_path).exists()
    assert p.prune_raw({"espn/scoreboard": 30}, later) == 0
    assert p.replay("espn", "scoreboard", only_failed=False) == 0  # pruned rows are skipped


def test_pipeline_records_http_errors(sessions, tmp_path):
    transport = httpx.MockTransport(lambda req: httpx.Response(404, content=b'{"error": "none"}'))
    p = Pipeline(HttpClient("test", default_min_interval=0, transport=transport), RawStore(tmp_path), sessions)
    assert p.fetch("espn", "prop_bets", "https://example.test/x", ok_statuses=frozenset({200, 404})) is None
    with sessions() as s:
        assert s.scalar(select(FetchLog.status)) == 404


def test_upsert_batches_past_parameter_limit(session):
    from sports_betting.db.models import League
    from sports_betting.db.repo import upsert

    rows = [{"sport": "s", "code": f"c{i}", "name": "n"} for i in range(25_000)]  # 75k params in one go
    upsert(session, League, rows, ["sport", "code"], ["name"])
    assert count(session, League) == 25_000
