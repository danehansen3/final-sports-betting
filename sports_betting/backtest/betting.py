"""Bet selection, sizing and P&L. The same functions price live proposals (live/predict.py), so the
backtest and live use one definition of edge, fees and stake."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from sports_betting.features.data import american_to_decimal


@dataclass(frozen=True)
class SizingConfig:
    """Daily rule: rank the day's candidates (by `rank_by`), take the top `max_bets_per_day` that clear the
    minimum edge, stake each at `kelly_fraction` x Kelly, capped at `max_stake` of bankroll.

    Minimum edge: `min_edge` is expected return per $ (EV%). If `min_edge_points` is set it replaces it with
    p - cost >= min_edge_points, which doesn't favor cheap contracts (EV% = edge / price).
    rank_by: "ev" (EV%), "growth" (expected log growth at the stake actually placed) or "edge" (points)."""
    kelly_fraction: float = 0.25
    min_edge: float = 0.02  # required expected return per $ staked, after fees
    max_stake: float = 0.03  # cap per bet, fraction of bankroll
    max_bets_per_day: int = 3
    max_daily_exposure: float = 0.15  # backstop only; top-N x max_stake normally stays below it
    rank_by: str = "ev"
    min_edge_points: float | None = None


def kalshi_fee_per_contract(price: np.ndarray | float, rate: float = 0.07) -> np.ndarray | float:
    """Kalshi taker fee ≈ rate * P * (1 - P) per $1 contract (charged per order, rounded up to the cent;
    the per-contract approximation is slightly optimistic for small orders)."""
    p = np.asarray(price, dtype=float)
    return rate * p * (1 - p)


def binary_contract_bet(p_win: np.ndarray, ask: np.ndarray, fee_rate: float = 0.07) -> pd.DataFrame:
    """Buying YES at `ask` pays $1 if it wins. Returns all-in cost, expected return per $ and Kelly fraction."""
    cost = ask + kalshi_fee_per_contract(ask, fee_rate)
    ev = p_win / cost - 1.0
    kelly = np.clip((p_win - cost) / (1.0 - cost), 0, None)
    return pd.DataFrame({"cost": cost, "ev": ev, "kelly": kelly})


def decimal_odds_bet(p_win: np.ndarray, decimal_odds: np.ndarray) -> pd.DataFrame:
    """Sportsbook bet at decimal odds (vig already in the price)."""
    ev = p_win * decimal_odds - 1.0
    kelly = np.clip(ev / (decimal_odds - 1.0), 0, None)
    return pd.DataFrame({"cost": 1.0 / decimal_odds, "ev": ev, "kelly": kelly})


def expected_log_growth(p_win, cost, frac):
    """E[log(bankroll multiple)] of staking `frac` of bankroll on a $1 contract costing `cost` (fee incl.)."""
    p, c, f = (np.asarray(v, dtype=float) for v in (p_win, cost, frac))
    return p * np.log1p(f * (1 / c - 1)) + (1 - p) * np.log1p(-f)


def stake_fraction(bets: pd.DataFrame, cfg: SizingConfig) -> pd.Series:
    return (cfg.kelly_fraction * bets.kelly).clip(upper=cfg.max_stake)


def rank_score(bets: pd.DataFrame, cfg: SizingConfig) -> pd.Series:
    if cfg.rank_by == "ev":
        return bets.ev
    if cfg.rank_by == "edge":
        return bets.p_win - bets.cost
    if cfg.rank_by == "growth":
        return pd.Series(expected_log_growth(bets.p_win, bets.cost, stake_fraction(bets, cfg)), index=bets.index)
    raise ValueError(f"unknown rank_by {cfg.rank_by!r}")


def eligible(bets: pd.DataFrame, cfg: SizingConfig) -> pd.Series:
    if cfg.min_edge_points is not None:
        return (bets.p_win - bets.cost) >= cfg.min_edge_points
    return bets.ev >= cfg.min_edge


def size_bets(bets: pd.DataFrame, bankroll: float, cfg: SizingConfig) -> pd.Series:
    """Stake (in $) per candidate: only the day's top-N (by cfg.rank_by) that clear the minimum edge get a
    stake, each fractional Kelly capped per bet. Everything else gets 0."""
    ok = eligible(bets, cfg)
    rank = rank_score(bets, cfg).where(ok).groupby(bets.bet_day).rank(ascending=False, method="first")
    chosen = ok & (rank <= cfg.max_bets_per_day)
    frac = stake_fraction(bets, cfg).where(chosen, 0.0)
    day_total = frac.groupby(bets.bet_day).transform("sum")
    scale = (cfg.max_daily_exposure / day_total).clip(upper=1.0).fillna(1.0)
    return frac * scale * bankroll


def explain(row) -> str:
    """One-line, human-readable rationale for a bet."""
    fee = row.cost - row.ask
    return (f"{row.team} to win: model {row.p_win:.0%}, price {row.ask * 100:.0f}c + {fee * 100:.1f}c fee "
            f"= {row.cost * 100:.1f}c -> EV {row.ev:+.1%}, stake ${row.stake:,.2f} "
            f"({row.contracts} contracts, Kelly {row.kelly:.1%})")


def simulate(bets: pd.DataFrame, cfg: SizingConfig, bankroll: float = 1.0) -> pd.DataFrame:
    """Day-by-day bankroll simulation. bets needs: bet_day, ev, kelly, cost, won (0/1), and optionally
    payout (what one contract settled at, 0..1; a voided market settles in between). Stakes are sized from
    the bankroll at the start of each day; stake buys stake / cost contracts."""
    out = []
    for day, d in bets.sort_values("bet_day").groupby("bet_day", sort=True):
        stake = size_bets(d, bankroll, cfg)
        payout = d.payout if "payout" in d else d.won
        pnl = stake / d.cost * payout - stake
        out.append(d.assign(stake=stake, pnl=pnl, bankroll_before=bankroll))
        bankroll += float(pnl.sum())
    res = pd.concat(out) if out else bets.assign(stake=0.0, pnl=0.0, bankroll_before=bankroll)
    return res[res.stake > 0]


def summarize(sim: pd.DataFrame, start_bankroll: float = 1.0) -> pd.Series:
    if sim.empty:
        return pd.Series({"bets": 0})
    daily = sim.groupby("bet_day").agg(pnl=("pnl", "sum"), before=("bankroll_before", "first"))
    equity = start_bankroll + daily.pnl.cumsum()
    drawdown = (equity / equity.cummax() - 1).min()
    s = {"bets": len(sim), "staked": sim.stake.sum(), "pnl": sim.pnl.sum(),
         "roi": sim.pnl.sum() / sim.stake.sum(), "win_rate": sim.won.mean(),
         "final_bankroll": float(equity.iloc[-1]), "max_drawdown": float(drawdown),
         "avg_edge": sim.ev.mean()}
    if "clv" in sim:
        s["avg_clv"] = sim.clv.mean()
        s["beat_close_rate"] = (sim.clv > 0).mean()
    return pd.Series(s)


# --- price sources ------------------------------------------------------------------------------

def sportsbook_candidates(preds: pd.DataFrame, engine: Engine, book: str = "PinnacleSports.com") -> pd.DataFrame:
    """Both sides of every game at one book's pre-game moneyline (close, else last listed)."""
    lines = pd.read_sql(text("""
        SELECT DISTINCT ON (game_id, selection) game_id, selection, price_american
        FROM game.book_line WHERE market='ml' AND book=:book AND phase IN ('close','last')
          AND price_american IS NOT NULL
        ORDER BY game_id, selection, CASE phase WHEN 'close' THEN 0 ELSE 1 END"""), engine, params={"book": book})
    if lines.empty:
        return pd.DataFrame()
    m = preds.merge(lines, on="game_id")
    home = m.selection == "home"
    m["p_win"] = np.where(home, m.p_home, 1 - m.p_home)
    m["won"] = np.where(home, m.y, 1 - m.y)
    m["decimal"] = american_to_decimal(m.price_american)
    priced = decimal_odds_bet(m.p_win.to_numpy(), m.decimal.to_numpy())
    m = pd.concat([m.reset_index(drop=True), priced], axis=1)
    m["bet_day"] = m.scheduled_at.dt.tz_convert("America/New_York").dt.date
    return _best_side(m)


def kalshi_candidates(preds: pd.DataFrame, engine: Engine, minutes_before_tip: int = 60) -> pd.DataFrame:
    """Each team's game-winner contract priced at the yes ask of the last hourly candle that closed at
    least `minutes_before_tip` before tip-off. CLV = last traded price before tip minus entry ask."""
    candles = pd.read_sql(text("""
        SELECT m.game_id, m.team_id, c.period_end, c.yes_ask_close, c.price_close
        FROM snap.exchange_market m JOIN snap.exchange_candle c ON c.market_id = m.id
        WHERE m.venue='kalshi' AND m.market_kind='game_winner' AND m.game_id IS NOT NULL"""), engine)
    if candles.empty:
        return pd.DataFrame()
    candles["period_end"] = pd.to_datetime(candles.period_end, utc=True)
    m = candles.merge(preds, on="game_id")
    decision = m.scheduled_at - pd.Timedelta(minutes=minutes_before_tip)
    entry = (m[(m.period_end <= decision) & m.yes_ask_close.notna() & (m.yes_ask_close > 0) & (m.yes_ask_close < 1)]
             .sort_values("period_end").groupby(["game_id", "team_id"]).tail(1))
    close = (m[(m.period_end <= m.scheduled_at) & m.price_close.notna()]
             .sort_values("period_end").groupby(["game_id", "team_id"]).tail(1)[["game_id", "team_id", "price_close"]]
             .rename(columns={"price_close": "close_price"}))
    e = entry.drop(columns=["price_close"]).merge(close, on=["game_id", "team_id"], how="left")
    home = e.team_id == e.home_team_id
    e["p_win"] = np.where(home, e.p_home, 1 - e.p_home)
    e["won"] = np.where(home, e.y, 1 - e.y)
    e["ask"] = e.yes_ask_close.astype(float)
    priced = binary_contract_bet(e.p_win.to_numpy(), e.ask.to_numpy())
    e = pd.concat([e.reset_index(drop=True), priced], axis=1)
    e["clv"] = e.close_price.astype(float) - e.ask
    e["bet_day"] = e.scheduled_at.dt.tz_convert("America/New_York").dt.date
    return _best_side(e)


def _best_side(c: pd.DataFrame) -> pd.DataFrame:
    """At most one bet per game: the side with the higher expected return."""
    return c.sort_values("ev", ascending=False).drop_duplicates("game_id").sort_values("scheduled_at")
