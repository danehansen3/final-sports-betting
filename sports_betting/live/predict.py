"""Live predictions and bet proposals. Uses the same feature builder, model, pricing (fees/edge) and
sizing functions as the walk-forward backtest; only the clock differs."""

import logging
from datetime import timedelta
from math import floor

import numpy as np
import pandas as pd
from sqlalchemy import text

from sports_betting.backtest.betting import SizingConfig, binary_contract_bet, explain, size_bets
from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import utcnow
from sports_betting.db.models import Prediction, Proposal
from sports_betting.db.session import get_engine, session_scope
from sports_betting.features.build import build_features
from sports_betting.models.registry import load_production

log = logging.getLogger(__name__)

LATEST_QUOTES = text("""
    SELECT DISTINCT ON (m.id) m.id AS market_id, m.ticker, m.game_id, m.team_id,
           q.yes_ask, q.observed_at, q.status
    FROM snap.exchange_market m
    JOIN snap.exchange_quote_snapshot q ON q.market_id = m.id
    WHERE m.venue = 'kalshi' AND m.market_kind = 'game_winner' AND m.game_id = ANY(:games)
    ORDER BY m.id, q.observed_at DESC""")


def run_predict(sizing: SizingConfig | None = None, max_quote_age_min: int = 45) -> pd.DataFrame:
    sizing = sizing or SizingConfig()
    st = get_settings()
    loaded = load_production(st.production_model)
    if loaded is None:
        log.info("no production model '%s' trained yet; skipping predictions", st.production_model)
        return pd.DataFrame()
    version, model = loaded
    engine = get_engine()
    now = utcnow()
    ff = build_features(engine)
    g = ff.games
    upcoming = g[(g.state == "pre") & (g.scheduled_at > now)
                 & (g.scheduled_at < now + timedelta(hours=st.predict_horizon_hours))].copy()
    skipped = int((~upcoming.prev_final).sum())  # a team's previous game isn't final yet
    upcoming = upcoming[upcoming.prev_final]
    if upcoming.empty:
        log.info("no upcoming games to predict (skipped %d awaiting results)", skipped)
        return pd.DataFrame()
    upcoming["p_home"] = model.predict(upcoming)

    with session_scope() as s:
        pred_ids = {}
        for r in upcoming.itertuples():
            p = Prediction(model_name=st.production_model, model_version=version, game_id=r.game_id, as_of=now,
                           p_home=round(float(r.p_home), 6),
                           market_p_home=None if pd.isna(r.market_p_home) else round(float(r.market_p_home), 6))
            s.add(p)
            s.flush()
            pred_ids[r.game_id] = p.id

    if not st.proposals_enabled:
        log.info("predicted %d games; proposals disabled (SB_PROPOSALS_ENABLED)", len(upcoming))
        return pd.DataFrame()

    quotes = pd.read_sql(LATEST_QUOTES, engine, params={"games": upcoming.game_id.tolist()})
    quotes["observed_at"] = pd.to_datetime(quotes.observed_at, utc=True)
    quotes = quotes[(quotes.status == "active") & quotes.yes_ask.notna()
                    & (quotes.observed_at > now - timedelta(minutes=max_quote_age_min))]
    if quotes.empty:
        log.info("predicted %d games; no fresh Kalshi quotes to price", len(upcoming))
        return upcoming[["game_id", "home_abbr", "away_abbr", "scheduled_at", "p_home"]]

    c = quotes.merge(upcoming[["game_id", "home_team_id", "home_abbr", "away_abbr", "scheduled_at", "p_home"]],
                     on="game_id")
    c["p_win"] = np.where(c.team_id == c.home_team_id, c.p_home, 1 - c.p_home)
    c["ask"] = c.yes_ask.astype(float)
    c = pd.concat([c.reset_index(drop=True), binary_contract_bet(c.p_win.to_numpy(), c.ask.to_numpy())], axis=1)
    c["bet_day"] = c.scheduled_at.dt.tz_convert("America/New_York").dt.date
    c = c.sort_values("ev", ascending=False).drop_duplicates("game_id")  # one side per game, as in backtest
    c["stake"] = size_bets(c, st.bankroll, sizing)
    c["contracts"] = [floor(st_ / cost) for st_, cost in zip(c.stake, c.cost, strict=True)]
    bets = c[c.contracts > 0].copy()
    abbr = dict(zip(upcoming.home_team_id, upcoming.home_abbr, strict=False))
    abbr.update(zip(upcoming.away_team_id, upcoming.away_abbr, strict=False))
    bets["team"] = bets.team_id.map(abbr)
    bets["rationale"] = [explain(r) for r in bets.itertuples()]

    with session_scope() as s:
        for r in bets.itertuples():
            s.add(Proposal(prediction_id=pred_ids[r.game_id], game_id=r.game_id, venue="kalshi",
                           market_id=r.market_id, ticker=r.ticker, team_id=r.team_id, p_win=round(r.p_win, 6),
                           ask=r.ask, quote_observed_at=r.observed_at, cost=round(r.cost, 5), ev=round(r.ev, 5),
                           kelly=round(r.kelly, 5), stake=round(r.stake, 2), contracts=r.contracts,
                           status="proposed", created_at=now))
    log.info("predicted %d games, %d proposals (skipped %d awaiting results)", len(upcoming), len(bets), skipped)
    return bets[["away_abbr", "home_abbr", "scheduled_at", "ticker", "rationale"]]
