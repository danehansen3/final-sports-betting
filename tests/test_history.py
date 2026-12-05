"""Phase 3-4 loaders: box scores (ESPN + stats.nba.com), historical lines, Kalshi history."""

import json
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select

from sports_betting.db.models import BookLine, ExchangeCandle, ExchangeMarket, PlayerBox, TeamBox
from sports_betting.ingest.resolve.ids import lookup
from sports_betting.ingest.resolve.nba import seed_nba
from sports_betting.ingest.sources.espn import handlers as espn
from sports_betting.ingest.sources.espn import parse as espn_parse
from sports_betting.ingest.sources.kalshi import handlers as kalshi
from sports_betting.ingest.sources.nba_stats import handlers as nba
from tests.conftest import load_fixture

NBA = {"sport": "basketball", "league": "nba"}
T0 = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
STATS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf")


def test_parse_summary_2009_and_2025():
    old = espn_parse.parse_summary_box(load_fixture("espn_summary_290115017.json"))
    assert {t["is_home"] for t in old["teams"]} == {True, False}
    nj = next(t for t in old["teams"] if t["is_home"])
    assert nj["pts"] == 99 and nj["fgm"] is not None
    new = espn_parse.parse_summary_box(load_fixture("espn_summary_401809238.json"))
    dnp = [p for p in new["players"] if p["did_not_play"]]
    assert dnp and dnp[0]["dnp_reason"] and dnp[0]["minutes"] is None
    played = [p for p in new["players"] if not p["did_not_play"]]
    for team in new["teams"]:
        assert team["pts"] == sum(p["pts"] for p in played if p["espn_team_id"] == team["espn_team_id"])


def test_parse_calendar():
    dates = espn_parse.parse_calendar(load_fixture("espn_scoreboard_20090115.json"))
    assert dates[0].isoformat() == "2008-10-05" and len(dates) > 200


def test_odds_history_2016_has_pinnacle(session, make_fetched):
    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20160115.json"), NBA, T0))
    r = espn.load_odds_history(session, make_fetched("espn", "odds_history", load_fixture("espn_odds_400828480_2016.json"),
                                                     {**NBA, "event_id": "400828480"}, T0))
    assert r["books"] >= 5
    books = set(session.scalars(select(BookLine.book)))
    assert "PinnacleSports.com" in books
    ml = session.scalars(select(BookLine).where(BookLine.book == "PinnacleSports.com", BookLine.market == "ml")).all()
    assert {m.selection for m in ml} == {"home", "away"} and all(m.phase == "last" for m in ml)


def test_espn_and_nba_stats_boxes_agree(session, make_fetched):
    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20090115.json"), NBA, T0))
    espn.load_summary(session, make_fetched("espn", "summary", load_fixture("espn_summary_290115017.json"),
                                            {**NBA, "event_id": "290115017"}, T0))
    t = nba.load_team_game_log(session, make_fetched("nba_stats", "team_game_log",
                                                     load_fixture("nba_stats_team_log_20090115.json"), NBA, T0))
    assert t["unmatched_games"] == 0 and t["team_rows"] == 6
    p = nba.load_player_game_log(session, make_fetched("nba_stats", "player_game_log",
                                                       load_fixture("nba_stats_player_log_20090115.json"), NBA, T0))
    assert p["unmatched_game_rows"] == 0

    gid = lookup(session, "game", "espn", "290115017")
    boxes = {(b.team_id, b.source): b for b in session.scalars(select(TeamBox).where(TeamBox.game_id == gid))}
    for team_id in {k[0] for k in boxes}:
        e, n = boxes[(team_id, "espn")], boxes[(team_id, "nba_stats")]
        assert e.is_home == n.is_home
        assert {c: getattr(e, c) for c in STATS} == {c: getattr(n, c) for c in STATS}

    # every nba_stats player in the ESPN-loaded game matched an ESPN player (no duplicates created)
    sources = {}
    for b in session.scalars(select(PlayerBox).where(PlayerBox.game_id == gid, PlayerBox.did_not_play.is_(False))):
        sources.setdefault(b.player_id, set()).add(b.source)
    assert all(v == {"espn", "nba_stats"} for v in sources.values())
    assert p["matched_game_roster"] == len(sources)


def test_kalshi_history_and_candles(session, make_fetched):
    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20261205.json"), NBA, T0))
    ev = load_fixture("kalshi_events_KXNBAGAME.json")["events"][0]
    markets = [{**m, "status": "finalized", "result": "yes" if i == 0 else "no"} for i, m in enumerate(ev["markets"])]
    r = kalshi.load_markets_history(session, make_fetched(
        "kalshi", "markets_history", {"markets": markets, "cursor": ""},
        {**NBA, "series_ticker": "KXNBAGAME", "market_kind": "game_winner", "historical": True}, T0))
    assert r == {"markets": 2, "unmatched_game_events": 0}
    m = session.scalars(select(ExchangeMarket).where(ExchangeMarket.result == "yes")).one()
    assert m.game_id and m.team_id and m.extra["historical"] is True

    candle = {"end_period_ts": 1791082800, "open_interest": "10.5", "volume": "3",
              "price": {"open": "0.55", "high": "0.6", "low": "0.5", "close": "0.58", "mean": "0.56"},
              "yes_bid": {"close": "0.57"}, "yes_ask": {"close": "0.59"}}
    kalshi.load_candles(session, make_fetched("kalshi", "candles", {"candlesticks": [candle], "ticker": m.ticker},
                                              {**NBA, "market_id": m.id, "interval_min": 60}, T0))
    c = session.scalars(select(ExchangeCandle)).one()
    assert c.price_close == Decimal("0.58") and c.yes_ask_close == Decimal("0.59")


def test_current_season_year():
    from datetime import date

    from sports_betting.ingest.jobs.nba import current_season_year

    assert current_season_year(date(2026, 12, 4)) == 2027
    assert current_season_year(date(2027, 6, 10)) == 2027
    assert current_season_year(date(2027, 8, 1)) == 2028


def test_polymarket_moneyline_matches_game_and_teams(session, make_fetched):
    from sports_betting.db.models import ExchangeQuoteSnapshot, Team
    from sports_betting.ingest.sources.polymarket import handlers as poly
    from sports_betting.ingest.sources.polymarket import parse as poly_parse

    assert poly_parse.slug_codes("nba-pho-lal-2026-01-02") == ("PHX", "LAL")
    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20261205.json"), NBA, T0))
    r = poly.load_events(session, make_fetched("polymarket", "events", load_fixture("polymarket_events_bosdet.json"),
                                               {**NBA, "closed": False}, T0))
    assert r["unmatched_game_events"] == 0 and r["markets"] == 2
    gid = lookup(session, "game", "espn", "401909452")
    mkts = session.scalars(select(ExchangeMarket).where(ExchangeMarket.venue == "polymarket")).all()
    assert {m.game_id for m in mkts} == {gid}
    assert {session.get(Team, m.team_id).abbr for m in mkts} == {"BOS", "DET"}
    quotes = {q.market_id: q for q in session.scalars(select(ExchangeQuoteSnapshot))}
    a, b = (quotes[m.id] for m in mkts)
    assert a.yes_ask + b.yes_bid == 1 and a.yes_bid + b.yes_ask == 1  # complementary books


def test_polymarket_pagination_stops_if_cursor_ignored(sessions, tmp_path):
    import httpx

    from sports_betting.ingest.http import HttpClient
    from sports_betting.ingest.pipeline import Pipeline
    from sports_betting.ingest.raw_store import RawStore
    from sports_betting.ingest.sources.polymarket.client import PolymarketClient

    page = {"events": [{"slug": "nba-bos-det-2026-12-05", "markets": []}], "next_cursor": "abc"}
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=page))  # same page forever
    p = Pipeline(HttpClient("test", default_min_interval=0, transport=transport), RawStore(tmp_path), sessions)
    pages = list(PolymarketClient(p, "basketball", "nba").game_events(closed=True))
    assert len(pages) == 2  # second request repeats the first page -> stop


def test_summary_without_stats_yields_no_team_box():
    """~13% of ESPN games 2012-13..2017-18 list players with only '--'/0 stats; we load no box for them
    (stats.nba.com covers those games)."""
    box = espn_parse.parse_summary_box(load_fixture("espn_summary_no_team_stats.json"))
    assert box["teams"] == []
    assert box["players"] and all(p["did_not_play"] for p in box["players"])


def _prop(slug, name, line, prices, closed, bid=None, ask=None, kind="points"):
    return {"slug": slug, "sportsMarketType": kind, "question": f"{name}: Points O/U {line}", "line": line,
            "outcomes": '["Yes", "No"]', "outcomePrices": json.dumps(prices), "clobTokenIds": '["111", "222"]',
            "closed": closed, "bestBid": bid, "bestAsk": ask, "volumeNum": 120.5,
            "gameStartTime": "2026-12-06 00:30:00+00"}


def test_polymarket_player_props_parse_and_link(session, make_fetched):
    import copy

    from sports_betting.db.models import Player
    from sports_betting.ingest.resolve import entities
    from sports_betting.ingest.resolve.ids import league_id
    from sports_betting.ingest.sources.polymarket import handlers as poly
    from sports_betting.ingest.sources.polymarket import parse as poly_parse

    ev = {"slug": "nba-bos-det-2026-12-05", "markets": [
        _prop("tatum-25pt5", "Jayson Tatum", 25.5, ["1", "0"], True),
        _prop("tatum-30pt5", "Jayson Tatum", 30.5, ["0.5", "0.5"], True),
        _prop("nobody-10pt5", "Nobody Known", 10.5, ["0.4", "0.6"], False, bid=0.38, ask=0.42),
        {"slug": "spread", "sportsMarketType": "spreads", "question": "Spread: X (-2.5)", "line": -2.5}]}
    rows = {r["ticker"]: r for r in poly_parse.prop_rows(ev)}
    assert set(rows) == {"tatum-25pt5", "tatum-30pt5", "nobody-10pt5"}
    assert rows["tatum-25pt5"]["result"] == "yes" and rows["tatum-25pt5"]["line"] == Decimal("25.5")
    assert rows["tatum-30pt5"]["result"] == "void" and rows["nobody-10pt5"]["result"] is None
    assert rows["tatum-25pt5"]["token_id"] == "111" and rows["tatum-25pt5"]["market_kind"] == "player_pts"

    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20261205.json"), NBA, T0))
    lid = league_id(session, "basketball", "nba")
    pid = entities.upsert_player(session, lid, "espn", "4065648", "Jayson Tatum")
    session.get(Player, pid).team_id = lookup(session, "team", "kalshi", "BOS")
    data = copy.deepcopy(load_fixture("polymarket_events_bosdet.json"))
    data["events"][0]["markets"] += ev["markets"][:3]
    r = poly.load_events(session, make_fetched("polymarket", "events", data, {**NBA, "closed": False}, T0))
    assert r["unmatched_prop_players"] == 1  # "Nobody Known"
    m = session.scalars(select(ExchangeMarket).where(ExchangeMarket.ticker == "tatum-25pt5")).one()
    assert m.player_id == pid and m.market_kind == "player_pts" and m.floor_strike == Decimal("25.5")
    assert m.game_id == lookup(session, "game", "espn", "401909452") and m.strike_type == "greater"


def test_polymarket_trades_become_yes_equivalent_candles(session, make_fetched):
    """Polymarket prop prices come from the fill tape: a No fill at q is a Yes fill at 1 - q, and fills are
    bucketed into 5-minute candles (close = last fill, mean = VWAP)."""
    from sports_betting.ingest.sources.polymarket import handlers as poly

    seed_nba(session)
    espn.load_scoreboard(session, make_fetched("espn", "scoreboard", load_fixture("espn_scoreboard_20261205.json"), NBA, T0))
    poly.load_events(session, make_fetched("polymarket", "events", load_fixture("polymarket_events_bosdet.json"),
                                           {**NBA, "closed": False}, T0))
    mid = session.scalars(select(ExchangeMarket.id).where(ExchangeMarket.venue == "polymarket")).first()
    t = int(datetime(2026, 12, 5, 23, 1, tzinfo=UTC).timestamp())
    data = {"data": [  # newest first, as the API returns them
        {"timestamp": t + 400, "price": 0.40, "outcome_index": 1, "size": 100},  # No @ .40 = Yes @ .60
        {"timestamp": t + 60, "price": 0.55, "outcome_index": 0, "size": 300},
        {"timestamp": t, "price": 0.50, "outcome_index": 0, "size": 100},
        {"timestamp": t + 10, "price": 0.5, "outcome_index": None, "size": 5}],  # malformed: skipped
        "pagination": {"has_more": False}}
    r = poly.load_trades(session, make_fetched("polymarket", "trades", data,
                                               {**NBA, "market_id": mid, "interval_min": 5}, T0))
    assert r == {"trades": 3, "trade_candles": 2}
    c = session.scalars(select(ExchangeCandle).where(ExchangeCandle.market_id == mid, ExchangeCandle.interval_min == 5)
                        .order_by(ExchangeCandle.period_end)).all()
    assert [x.period_end for x in c] == [datetime(2026, 12, 5, 23, 5, tzinfo=UTC), datetime(2026, 12, 5, 23, 10, tzinfo=UTC)]
    assert c[0].price_open == Decimal("0.5") and c[0].price_close == Decimal("0.55")
    assert c[0].price_mean == Decimal("0.5375") and c[0].volume == Decimal(400)
    assert c[1].price_close == Decimal("0.6")
