"""Historical backfills (Phases 3-4). Every step is resumable: work already done is detected from the
DB / fetch log and skipped, so a backfill can be stopped and restarted at any time."""

import logging
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from sqlalchemy import text

from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import et_date, utcnow
from sports_betting.db.session import session_scope
from sports_betting.ingest.jobs.common import job_run, step
from sports_betting.ingest.pipeline import Pipeline
from sports_betting.ingest.resolve.nba import seed_nba
from sports_betting.ingest.sources.espn import parse as espn_parse
from sports_betting.ingest.sources.espn.client import EspnClient
from sports_betting.ingest.sources.kalshi.client import KalshiClient
from sports_betting.ingest.sources.nba_stats.client import SEASON_TYPES, NbaStatsClient
from sports_betting.ingest.sources.polymarket.client import PolymarketClient

log = logging.getLogger(__name__)
SPORT, LEAGUE = "basketball", "nba"
GAME_SEASON_TYPES = (2, 3, 5)  # regular, postseason, play-in (ESPN); preseason is skipped


def _progress(label: str, items: list, fn: Callable[[object], None], p: Pipeline, every: int = 250) -> None:
    t0 = time.monotonic()
    for i, item in enumerate(items, 1):
        step(p, f"{label} {item}", lambda item=item: fn(item))
        if i % every == 0 or i == len(items):
            rate = i / max(time.monotonic() - t0, 1e-9)
            log.info("%s: %d/%d (%.1f/s, ~%.0f min left)", label, i, len(items), rate,
                     (len(items) - i) / rate / 60)


def _query(sql: str, **params) -> list:
    with session_scope() as s:
        return list(s.execute(text(sql), params).scalars())


# --- ESPN -----------------------------------------------------------------------------------------

def espn_season_dates(p: Pipeline, espn: EspnClient, year: int) -> list[date]:
    """All game dates of an ESPN season year, from the calendar on a mid-season scoreboard."""
    f = espn.scoreboard(date(year, 1, 15))
    p.process(f)
    return espn_parse.parse_calendar(f.data)


def fill_espn_scoreboards(p: Pipeline, years: Iterable[int]) -> None:
    """Load games for every calendar date of the given seasons. Dates the daily job covers are left to it."""
    espn = EspnClient(p, SPORT, LEAGUE)
    cutoff = et_date(utcnow()) - timedelta(days=2)
    done = set(_query("""SELECT query->>'dates' FROM raw.fetch_log
                         WHERE source='espn' AND endpoint='scoreboard' AND parse_status='ok'"""))
    for year in years:
        dates = [d for d in espn_season_dates(p, espn, year) if d < cutoff and d.strftime("%Y%m%d") not in done]
        log.info("season %d: %d scoreboard dates to fetch", year, len(dates))
        _progress(f"scoreboard {year}", dates, lambda d: p.process(espn.scoreboard(d)), p)


def fill_espn_games(p: Pipeline, years: Iterable[int], refresh_days: int = 0) -> None:
    """Box scores + lines for every completed game in `years` that doesn't have them yet.
    Shared by the historical backfill and the daily job, so both produce identical rows.
    `refresh_days` re-fetches games that finished recently, picking up official stat corrections
    so live-era rows end up as final as backfilled ones."""
    espn = EspnClient(p, SPORT, LEAGUE)
    years = list(years)
    # completed games only: ESPN marks postponed/canceled games state='post' with a 0-0 score
    season_filter = "s.year = ANY(:years) AND s.season_type = ANY(:types) AND g.status_name = 'STATUS_FINAL'"
    recent = "g.scheduled_at > now() - make_interval(days => :refresh_days)"
    params = {"years": years, "types": list(GAME_SEASON_TYPES), "refresh_days": refresh_days}
    summaries = _query(f"""
        SELECT x.external_key FROM game.game g
        JOIN ref.season s ON s.id = g.season_id
        JOIN ref.external_id x ON x.entity_type='game' AND x.source='espn' AND x.entity_id=g.id
        WHERE {season_filter} AND ({recent} OR (
              NOT EXISTS (SELECT 1 FROM game.team_box b WHERE b.game_id=g.id AND b.source='espn')
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='espn' AND f.endpoint='summary'
                          AND f.parse_status='ok' AND f.ctx->>'event_id'=x.external_key)))
        ORDER BY g.scheduled_at""", **params)
    odds = _query(f"""
        SELECT x.external_key FROM game.game g
        JOIN ref.season s ON s.id = g.season_id
        JOIN ref.external_id x ON x.entity_type='game' AND x.source='espn' AND x.entity_id=g.id
        WHERE {season_filter} AND ({recent} OR
              NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='espn' AND f.endpoint='odds_history'
                          AND f.status IN (200, 404) AND f.parse_status <> 'error'
                          AND f.ctx->>'event_id'=x.external_key))
        ORDER BY g.scheduled_at""", **params)
    log.info("summaries to fetch: %d, odds to fetch: %d", len(summaries), len(odds))

    def process_optional(fetched):
        if fetched is not None:
            p.process(fetched)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(_progress, "summaries", summaries, lambda ev: p.process(espn.summary(ev)), p),
            pool.submit(_progress, "odds_history", odds, lambda ev: process_optional(espn.odds_history(ev)), p),
        ]
        for j in jobs:
            j.result()


def backfill_espn(p: Pipeline, years: Iterable[int]) -> None:
    years = list(years)
    with job_run("backfill_espn", p):
        with session_scope(p.sessions) as s:
            seed_nba(s)
        fill_espn_scoreboards(p, years)
        fill_espn_games(p, years)


# --- stats.nba.com --------------------------------------------------------------------------------

def fill_nba_stats(p: Pipeline, years: Iterable[int], kinds: str = "TP") -> None:
    """Team logs first (they link NBA game ids to our games), then player logs. Completed seasons are
    fetched once; the latest season in `years` is always refreshed (it's still being played)."""
    client = NbaStatsClient(p)
    years = list(years)
    for kind in kinds:
        endpoint = "team_game_log" if kind == "T" else "player_game_log"
        done = {(r[0], r[1]) for r in _rows("""
            SELECT (ctx->>'espn_year')::int, ctx->>'season_type' FROM raw.fetch_log
            WHERE source='nba_stats' AND endpoint=:endpoint AND parse_status='ok'""", endpoint=endpoint)}
        for year in years:
            for st in SEASON_TYPES:
                if (year, st) in done and year != max(years):
                    continue
                step(p, f"{endpoint} {year} {st}", lambda y=year, st=st, k=kind: _process_nba(p, client, y, st, k))


def backfill_nba_stats(p: Pipeline, years: Iterable[int], kinds: str = "TP") -> None:
    with job_run("backfill_nba_stats", p):
        fill_nba_stats(p, years, kinds)


def _process_nba(p: Pipeline, client: NbaStatsClient, year: int, season_type: str, kind: str) -> None:
    f = client.game_log(year, season_type, kind)
    result = p.process(f) if f else {}
    log.info("nba_stats %s %d %s: %s", kind, year, season_type, result)


def _rows(sql: str, **params) -> list[tuple]:
    with session_scope() as s:
        return [tuple(r) for r in s.execute(text(sql), params)]


# --- Kalshi ---------------------------------------------------------------------------------------

HISTORY_SERIES = {"KXNBAGAME": "game_winner", "KXNBASPREAD": "spread", "KXNBATOTAL": "total"}


def fill_kalshi_markets(p: Pipeline, historical_modes: tuple[bool, ...] = (True, False),
                        series: dict[str, str] | None = None) -> None:
    """Settled markets. The daily job only needs the live API (historical_modes=(False,)); markets
    move to /historical some time after settlement, by which point we already have them."""
    kalshi = KalshiClient(p, get_settings().kalshi_base_url, SPORT, LEAGUE)
    for s_ticker, kind in (series or HISTORY_SERIES).items():
        for historical in historical_modes:
            def pull(s_ticker=s_ticker, kind=kind, historical=historical):
                n = 0
                for f in kalshi.settled_markets(s_ticker, kind, historical):
                    p.process(f)
                    n += len(f.data.get("markets", []))
                log.info("kalshi %s historical=%s: %d markets", s_ticker, historical, n)
            step(p, f"kalshi markets {s_ticker} hist={historical}", pull)


def fill_kalshi_candles(p: Pipeline, candle_series: tuple[str, ...] = ("KXNBAGAME",)) -> None:
    """Hourly price history for settled, game-linked markets that don't have it yet."""
    kalshi = KalshiClient(p, get_settings().kalshi_base_url, SPORT, LEAGUE)
    todo = _rows("""
        SELECT m.id, m.ticker, m.series_ticker, coalesce((m.extra->>'historical')::bool, false),
               extract(epoch FROM m.open_time)::bigint, extract(epoch FROM m.close_time)::bigint
        FROM snap.exchange_market m
        WHERE m.venue='kalshi' AND m.series_ticker = ANY(:series) AND m.result IS NOT NULL
          AND m.game_id IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM snap.exchange_candle c WHERE c.market_id = m.id)
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='kalshi' AND f.endpoint='candles'
                          AND f.status IN (200, 404) AND (f.ctx->>'market_id')::int = m.id)
        ORDER BY m.open_time""", series=list(candle_series))

    def candles(row):
        mid, ticker, s_ticker, hist, start, end = row
        f = kalshi.candles(mid, ticker, s_ticker, hist, start, end)
        if f is not None:
            p.process(f)

    log.info("kalshi candles to fetch: %d markets", len(todo))
    _progress("kalshi candles", todo, candles, p, every=500)


# Player-prop ladders ("X: 20+ points"). Kalshi keeps their history from 2025-11 (archived) and 2026-10 (live).
PROP_SERIES = {"KXNBAPTS": "player_pts", "KXNBAREB": "player_reb", "KXNBAAST": "player_ast",
               "KXNBA3PT": "player_3pm"}
PROP_CANDLE_HOURS = 48  # pre-tip history kept per prop market


def fill_kalshi_prop_candles(p: Pipeline, series: tuple[str, ...] = tuple(PROP_SERIES)) -> None:
    """Hourly pre-tip prices for settled prop markets. Only the window [tip - 48h, tip] is fetched, and
    markets listed after tip (Kalshi opens in-game ladders) are skipped: they can't be bet pre-game.
    Live (not yet archived) events come in one request per event; archived markets one per market."""
    kalshi = KalshiClient(p, get_settings().kalshi_base_url, SPORT, LEAGUE)
    base = """
        FROM snap.exchange_market m JOIN game.game g ON g.id = m.game_id
        WHERE m.venue='kalshi' AND m.series_ticker = ANY(:series) AND m.result IS NOT NULL
          AND g.status_name = 'STATUS_FINAL' AND m.open_time < g.scheduled_at
          AND NOT EXISTS (SELECT 1 FROM snap.exchange_candle c WHERE c.market_id = m.id)"""
    archived = _rows(f"""
        SELECT m.id, m.ticker, m.series_ticker,
               extract(epoch FROM greatest(m.open_time, g.scheduled_at - interval '{PROP_CANDLE_HOURS} hours'))::bigint,
               extract(epoch FROM g.scheduled_at)::bigint
        {base} AND coalesce((m.extra->>'historical')::bool, false)
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='kalshi' AND f.endpoint='candles'
                          AND f.status IN (200, 404) AND (f.ctx->>'market_id')::int = m.id)
        ORDER BY g.scheduled_at""", series=list(series))
    live = _rows(f"""
        SELECT m.event_ticker, min(m.series_ticker),
               extract(epoch FROM greatest(min(m.open_time), min(g.scheduled_at) - interval '{PROP_CANDLE_HOURS} hours'))::bigint,
               extract(epoch FROM min(g.scheduled_at))::bigint
        {base} AND NOT coalesce((m.extra->>'historical')::bool, false)
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='kalshi' AND f.endpoint='event_candles'
                          AND f.status IN (200, 404) AND f.ctx->>'event_ticker' = m.event_ticker)
        GROUP BY m.event_ticker ORDER BY min(g.scheduled_at)""", series=list(series))

    def one_market(row):
        mid, ticker, s_ticker, start, end = row
        f = kalshi.candles(mid, ticker, s_ticker, True, start, end)
        if f is not None:
            p.process(f)

    def one_event(row):
        ev, s_ticker, start, end = row
        for f in kalshi.event_candles(ev, s_ticker, start, end):
            p.process(f)

    log.info("kalshi prop candles to fetch: %d live events, %d archived markets", len(live), len(archived))
    _progress("kalshi prop event candles", live, one_event, p, every=100)
    _progress("kalshi prop market candles", archived, one_market, p, every=1000)


def fill_kalshi_prop_trades(p: Pipeline, series: tuple[str, ...] = tuple(PROP_SERIES)) -> None:
    """Pre-tip fill tape ([tip - 48h, tip]) for settled prop markets that traded before tip (per their
    hourly candles), newest games first. Needed to backtest resting orders: candles can't show fills."""
    kalshi = KalshiClient(p, get_settings().kalshi_base_url, SPORT, LEAGUE)
    todo = _rows(f"""
        SELECT m.id, m.ticker, coalesce((m.extra->>'historical')::bool, false),
               extract(epoch FROM greatest(m.open_time, g.scheduled_at - interval '{PROP_CANDLE_HOURS} hours'))::bigint,
               extract(epoch FROM g.scheduled_at)::bigint
        FROM snap.exchange_market m JOIN game.game g ON g.id = m.game_id
        WHERE m.venue='kalshi' AND m.series_ticker = ANY(:series) AND m.result IS NOT NULL
          AND g.status_name = 'STATUS_FINAL' AND m.open_time < g.scheduled_at
          AND EXISTS (SELECT 1 FROM snap.exchange_candle c WHERE c.market_id = m.id AND c.volume > 0
                      AND c.period_end <= g.scheduled_at)
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='kalshi' AND f.endpoint='trades'
                          AND f.status = 200 AND (f.ctx->>'market_id')::int = m.id)
        ORDER BY g.scheduled_at DESC""", series=list(series))

    def one(row):
        mid, ticker, historical, start, end = row
        for f in kalshi.trades(mid, ticker, historical, start, end):
            p.process(f)

    log.info("kalshi prop trade tapes to fetch: %d", len(todo))
    _progress("kalshi prop trades", todo, one, p, every=1000)


def backfill_kalshi(p: Pipeline) -> None:
    with job_run("backfill_kalshi", p):
        fill_kalshi_markets(p)
        fill_kalshi_candles(p)


def backfill_kalshi_props(p: Pipeline) -> None:
    with job_run("backfill_kalshi_props", p):
        fill_kalshi_markets(p, series=PROP_SERIES)
        fill_kalshi_prop_candles(p)


# --- Polymarket (consensus price, read-only) ------------------------------------------------------

def fill_polymarket(p: Pipeline, history_hours: int = 72) -> None:
    """Closed NBA game moneylines + hourly prices for the `history_hours` before each tip."""
    poly = PolymarketClient(p, SPORT, LEAGUE)
    step(p, "polymarket closed events", lambda: [p.process(f) for f in poly.game_events(closed=True)])
    todo = _rows("""
        SELECT m.id, m.extra->>'token_id', extract(epoch FROM m.close_time)::bigint
        FROM snap.exchange_market m
        WHERE m.venue='polymarket' AND m.market_kind='game_winner' AND m.game_id IS NOT NULL
          AND m.result IS NOT NULL AND m.close_time IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM snap.exchange_candle c WHERE c.market_id = m.id)
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='polymarket' AND f.endpoint='price_history'
                          AND f.status = 200 AND (f.ctx->>'market_id')::int = m.id)
        ORDER BY m.close_time""")

    def history(row):
        mid, token, tip = row
        f = poly.price_history(mid, token, tip - history_hours * 3600, tip)
        if f is not None:
            p.process(f)

    log.info("polymarket price histories to fetch: %d", len(todo))
    _progress("polymarket history", todo, history, p, every=500)


def fill_polymarket_props(p: Pipeline, history_hours: int = PROP_CANDLE_HOURS) -> None:
    """Hourly pre-tip prices for settled Polymarket player O/U markets that traded at all. Most alternate
    lines never trade (empty history), so markets with zero lifetime volume are skipped."""
    poly = PolymarketClient(p, SPORT, LEAGUE)
    todo = _rows("""
        SELECT m.id, m.extra->>'token_id', extract(epoch FROM g.scheduled_at)::bigint
        FROM snap.exchange_market m JOIN game.game g ON g.id = m.game_id
        WHERE m.venue='polymarket' AND m.market_kind LIKE 'player_%' AND m.result IS NOT NULL
          AND m.player_id IS NOT NULL AND g.status_name = 'STATUS_FINAL'
          AND coalesce((m.extra->>'volume')::numeric, 0) > 0
          AND NOT EXISTS (SELECT 1 FROM snap.exchange_candle c WHERE c.market_id = m.id)
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='polymarket' AND f.endpoint='price_history'
                          AND f.status = 200 AND (f.ctx->>'market_id')::int = m.id)
        ORDER BY g.scheduled_at""")

    def history(row):
        mid, token, tip = row
        f = poly.price_history(mid, token, tip - history_hours * 3600, tip)
        if f is not None:
            p.process(f)

    log.info("polymarket prop price histories to fetch: %d", len(todo))
    _progress("polymarket prop history", todo, history, p, every=1000)


def fill_polymarket_prop_trades(p: Pipeline) -> None:
    """The fill tape for settled Polymarket player O/U markets that traded. This, not prices-history, is
    the Polymarket prop price: those books are mostly empty, so the history's midpoint is noise."""
    poly = PolymarketClient(p, SPORT, LEAGUE)
    todo = _rows("""
        SELECT m.id, m.extra->>'condition_id'
        FROM snap.exchange_market m JOIN game.game g ON g.id = m.game_id
        WHERE m.venue='polymarket' AND m.market_kind LIKE 'player_%' AND m.result IS NOT NULL
          AND m.player_id IS NOT NULL AND g.status_name = 'STATUS_FINAL' AND m.extra ? 'condition_id'
          AND coalesce((m.extra->>'volume')::numeric, 0) > 0
          AND NOT EXISTS (SELECT 1 FROM raw.fetch_log f WHERE f.source='polymarket' AND f.endpoint='trades'
                          AND f.status = 200 AND (f.ctx->>'market_id')::int = m.id)
        ORDER BY g.scheduled_at""")

    def trades(row):
        for f in poly.trades(*row):
            p.process(f)

    log.info("polymarket prop trade tapes to fetch: %d", len(todo))
    _progress("polymarket prop trades", todo, trades, p, every=1000)


def backfill_polymarket(p: Pipeline) -> None:
    with job_run("backfill_polymarket", p):
        fill_polymarket(p)
        fill_polymarket_props(p)
        fill_polymarket_prop_trades(p)
