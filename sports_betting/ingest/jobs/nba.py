"""NBA daily refresh and intraday snapshot jobs."""

import logging
from datetime import date, datetime, timedelta

from sqlalchemy import func, select

from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import et_date, utcnow
from sports_betting.db.models import ExternalId, JobRun, Team
from sports_betting.db.session import session_scope
from sports_betting.ingest.jobs import backfill
from sports_betting.ingest.jobs.common import job_run, step
from sports_betting.ingest.pipeline import Pipeline
from sports_betting.ingest.resolve import entities
from sports_betting.ingest.resolve.ids import league_id
from sports_betting.ingest.resolve.nba import seed_nba
from sports_betting.ingest.sources.espn.client import EspnClient
from sports_betting.ingest.sources.espn.handlers import resolve_prop_players
from sports_betting.ingest.sources.kalshi.client import KalshiClient
from sports_betting.ingest.sources.kalshi.handlers import unsettled_tickers
from sports_betting.ingest.sources.polymarket.client import PolymarketClient
from sports_betting.live.predict import run_predict
from sports_betting.models.registry import retrain_if_stale

log = logging.getLogger(__name__)
SPORT, LEAGUE = "basketball", "nba"


def _clients(p: Pipeline) -> tuple[EspnClient, KalshiClient]:
    return EspnClient(p, SPORT, LEAGUE), KalshiClient(p, get_settings().kalshi_base_url, SPORT, LEAGUE)


def current_season_year(today: date) -> int:
    """ESPN season year (the calendar year the season ends): Aug-Dec belong to next year's season."""
    return today.year + 1 if today.month >= 8 else today.year


def run_daily(p: Pipeline, days_back: int = 2, days_ahead: int = 7) -> None:
    espn, kalshi = _clients(p)
    with job_run("nba_daily", p):
        with session_scope(p.sessions) as s:
            seed_nba(s)
        today = et_date(utcnow())
        for d in range(-days_back, days_ahead + 1):
            day = today + timedelta(days=d)
            step(p, f"scoreboard {day}", lambda day=day: p.process(espn.scoreboard(day)))

        with session_scope(p.sessions) as s:
            lid = league_id(s, SPORT, LEAGUE)
            espn_team_ids = s.scalars(
                select(ExternalId.external_key)
                .join(Team, Team.id == ExternalId.entity_id)
                .where(ExternalId.entity_type == "team", ExternalId.source == "espn", Team.league_id == lid)
            ).all()
        for tid in espn_team_ids:
            step(p, f"roster {tid}", lambda tid=tid: p.process(espn.roster(tid)))

        # Same fill functions as the historical backfill, limited to the current season, so live and
        # historical rows are produced by identical code.
        season = current_season_year(today)
        backfill.fill_espn_games(p, [season], refresh_days=3)
        backfill.fill_nba_stats(p, [season], "TP")
        backfill.fill_kalshi_markets(p, historical_modes=(False,))
        backfill.fill_kalshi_candles(p)
        backfill.fill_kalshi_markets(p, historical_modes=(False,), series=backfill.PROP_SERIES)
        backfill.fill_kalshi_prop_candles(p)
        backfill.fill_kalshi_prop_trades(p)
        backfill.fill_polymarket(p)
        backfill.fill_polymarket_props(p)
        backfill.fill_polymarket_prop_trades(p)

        with session_scope(p.sessions) as s:
            tickers = unsettled_tickers(s, utcnow())
        for i in range(0, len(tickers), 100):
            step(p, "kalshi settlement", lambda b=tickers[i:i + 100]: p.process(kalshi.markets(b)))

        with session_scope(p.sessions) as s:
            p.stats["props_players_backfilled"] = resolve_prop_players(s)

        step(p, "prune raw", lambda: p.prune_raw(get_settings().raw_retention_days, utcnow()))
        step(p, "retrain model", lambda: p.stats.__setitem__(
            "model_retrained", retrain_if_stale(get_settings().retrain_days)))


def snapshot_plan(now: datetime) -> tuple[bool, int, datetime | None]:
    """(due, interval_minutes, next_tip) based on the last successful snapshot and the slate."""
    st = get_settings()
    with session_scope() as s:
        lid = league_id(s, SPORT, LEAGUE)
        games = entities.upcoming_games(s, lid, now, now + timedelta(hours=st.snapshot_horizon_hours))
        last_ok = s.scalar(select(func.max(JobRun.started_at)).where(
            JobRun.job == "nba_snapshot", JobRun.status.in_(("ok", "partial"))))
    next_tip = games[0].scheduled_at if games else None
    until_tip = (next_tip - now) if next_tip else None
    if until_tip is None or until_tip > timedelta(hours=24):
        interval = st.snapshot_every_far
    elif until_tip <= timedelta(hours=2):
        interval = st.snapshot_every_near
    else:
        interval = st.snapshot_every_day
    # small tolerance so a scheduler firing slightly early still counts
    due = last_ok is None or now - last_ok >= timedelta(minutes=interval) - timedelta(seconds=90)
    return due, interval, next_tip


def run_snapshot(p: Pipeline, force: bool = False) -> bool:
    now = utcnow()
    due, interval, next_tip = snapshot_plan(now)
    if not (due or force):
        log.info("snapshot not due (every %d min, next tip %s)", interval, next_tip)
        return False
    espn, kalshi = _clients(p)
    st = get_settings()
    with job_run("nba_snapshot", p):
        today = et_date(now)
        for day in (today, today + timedelta(days=1)):
            step(p, f"scoreboard {day}", lambda day=day: p.process(espn.scoreboard(day)))
        step(p, "injuries", lambda: p.process(espn.injuries()))

        with session_scope(p.sessions) as s:
            lid = league_id(s, SPORT, LEAGUE)
            games = entities.upcoming_games(s, lid, now, now + timedelta(hours=st.snapshot_horizon_hours))
            events = [lookup_event(s, g.id) for g in games]
        p.stats["games_in_window"] = len(events)
        for ev in filter(None, events):
            step(p, f"odds {ev}", lambda ev=ev: _process_optional(p, espn.odds(ev)))
            step(p, f"props {ev}", lambda ev=ev: _process_optional(p, espn.prop_bets(ev)))

        poly = PolymarketClient(p, SPORT, LEAGUE)
        step(p, "polymarket open events", lambda: [p.process(f) for f in poly.game_events(closed=False)])

        for series, kind in st.kalshi_nba_series.items():
            def pull(series=series, kind=kind):
                for f in kalshi.events(series, kind):
                    p.process(f)
            step(p, f"kalshi {series}", pull)

        with session_scope(p.sessions) as s:
            p.stats["props_players_backfilled"] = resolve_prop_players(s)
        # Re-score upcoming games with the fresh injuries/quotes (no-op until a model is trained).
        step(p, "predict", lambda: p.stats.__setitem__("proposals", len(run_predict())))
    return True


def lookup_event(s, game_id: int) -> str | None:
    return s.scalar(select(ExternalId.external_key).where(
        ExternalId.entity_type == "game", ExternalId.source == "espn", ExternalId.entity_id == game_id))


def _process_optional(p: Pipeline, fetched) -> None:
    if fetched is None:
        p.stats["espn_not_posted"] = p.stats.get("espn_not_posted", 0) + 1
    else:
        p.process(fetched)

