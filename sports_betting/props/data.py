"""Loaders for player-prop modeling. Player games come from the box-score tables; prop markets and their
decision-time prices from the Kalshi tables. As with the game model, this is the only SQL in the props path."""

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from sports_betting.features.data import GAME_TYPES

# stat column -> Kalshi market_kind
STATS = {"pts": "player_pts", "reb": "player_reb", "ast": "player_ast", "fg3m": "player_3pm"}
KIND_TO_STAT = {v: k for k, v in STATS.items()}


def load_player_games(engine: Engine, sources: tuple[str, ...] = ("nba_stats", "espn")) -> pd.DataFrame:
    """One row per (game, player) the player actually played in (minutes > 0), finished games only."""
    order = " ".join(f"WHEN '{s}' THEN {i}" for i, s in enumerate(sources))
    sql = text(f"""
        SELECT DISTINCT ON (b.game_id, b.player_id) b.game_id, b.player_id, b.team_id, g.scheduled_at,
               s.year AS season, b.minutes, b.pts, b.oreb + b.dreb AS reb, b.ast, b.fg3m
        FROM game.player_box b
        JOIN game.game g ON g.id = b.game_id
        JOIN ref.season s ON s.id = g.season_id
        WHERE b.source = ANY(:sources) AND NOT b.did_not_play AND b.minutes > 0
          AND g.status_name = 'STATUS_FINAL' AND s.season_type = ANY(:types)
        ORDER BY b.game_id, b.player_id, CASE b.source {order} END""")
    df = pd.read_sql(sql, engine, params={"sources": list(sources), "types": list(GAME_TYPES)})
    df["scheduled_at"] = pd.to_datetime(df.scheduled_at, utc=True)
    df["minutes"] = df.minutes.astype(float)
    for c in STATS:
        df[c] = df[c].astype(float)
    return df.sort_values(["scheduled_at", "game_id", "player_id"]).reset_index(drop=True)


def load_prop_markets(engine: Engine, minutes_before_tip: int = 60) -> pd.DataFrame:
    """Kalshi "player: k+ <stat>" markets with prices known at the decision time (tip - minutes_before_tip).

    Lookahead guards:
      * only markets listed before the decision time (Kalshi also opens ladders during the game);
      * entry quote = the last hourly candle that *closed* at or before the decision time;
      * close quote (for CLV) = the last candle closing at or before tip.
    Kalshi's archive labels these ladders strike_type 'structured', the live API 'greater'; both settle YES iff
    stat >= ceil(floor_strike) (checked against box scores: 99.9% agree for both).
    Settlement: payout per YES contract = Kalshi settlement value (1, 0, or a 'fair price' when the player
    never took the court), falling back to the yes/no result.
    """
    kinds = list(STATS.values())
    markets = pd.read_sql(text("""
        SELECT m.id AS market_id, m.ticker, m.event_ticker, m.market_kind, m.game_id, m.player_id, m.team_id,
               m.floor_strike, m.strike_type, m.open_time, m.result,
               (m.extra->>'settlement_value')::numeric AS settlement_value, g.scheduled_at, s.year AS season
        FROM snap.exchange_market m
        JOIN game.game g ON g.id = m.game_id
        JOIN ref.season s ON s.id = g.season_id
        WHERE m.venue = 'kalshi' AND m.market_kind = ANY(:kinds) AND m.player_id IS NOT NULL
          AND m.strike_type IN ('greater', 'structured') AND m.floor_strike IS NOT NULL AND g.status_name = 'STATUS_FINAL'
          AND m.open_time <= g.scheduled_at - make_interval(mins => :mins)"""),
        engine, params={"kinds": kinds, "mins": minutes_before_tip})
    if markets.empty:
        return markets
    candles = pd.read_sql(text("""
        SELECT c.market_id, c.period_end, c.yes_bid_close AS bid, c.yes_ask_close AS ask, c.price_close,
               c.volume
        FROM snap.exchange_candle c JOIN snap.exchange_market m ON m.id = c.market_id
        JOIN game.game g ON g.id = m.game_id
        WHERE m.venue = 'kalshi' AND m.market_kind = ANY(:kinds) AND c.period_end <= g.scheduled_at"""),
        engine, params={"kinds": kinds})
    for c in ("scheduled_at", "open_time"):
        markets[c] = pd.to_datetime(markets[c], utc=True)
    candles["period_end"] = pd.to_datetime(candles.period_end, utc=True)
    for c in ("bid", "ask", "price_close", "volume"):
        candles[c] = candles[c].astype(float)
    candles = candles.merge(markets[["market_id", "scheduled_at"]], on="market_id")
    decision = candles.scheduled_at - pd.Timedelta(minutes=minutes_before_tip)
    entry = (candles[candles.period_end <= decision].sort_values("period_end").groupby("market_id").tail(1)
             [["market_id", "period_end", "bid", "ask"]].rename(columns={"period_end": "quote_at"}))
    close = (candles.sort_values("period_end").groupby("market_id").tail(1)
             [["market_id", "bid", "ask", "price_close"]]
             .rename(columns={"bid": "close_bid", "ask": "close_ask", "price_close": "close_last"}))
    m = markets.merge(entry, on="market_id").merge(close, on="market_id", how="left")
    m = m.merge(price_path(candles[candles.period_end <= decision], minutes_before_tip), on="market_id", how="left")
    m["stat"] = m.market_kind.map(KIND_TO_STAT)
    m["line"] = np.ceil(m.floor_strike.astype(float)).astype(int)  # "20+" (floor 19.5): YES iff stat >= 20
    sv = m.settlement_value.astype(float)
    m["payout"] = sv.where(sv.notna(), m.result.map({"yes": 1.0, "no": 0.0}))
    m["void"] = m.payout.notna() & ~m.payout.isin([0.0, 1.0])
    m["mid"] = (m.bid + m.ask) / 2
    m["close_mid"] = (m.close_bid + m.close_ask) / 2
    return m.drop(columns=["settlement_value"]).sort_values(["scheduled_at", "market_id"]).reset_index(drop=True)


def price_path(pre: pd.DataFrame, minutes_before_tip: int) -> pd.DataFrame:
    """How the market got to its decision-time quote, from candles closed at or before the decision only:
    open_mid (first two-sided quote), mid_3h (last two-sided quote >= 3h before the decision), cum_volume
    (contracts traded so far) and listed_h (hours from the first quote to the decision)."""
    two = pre[(pre.bid > 0) & (pre.ask < 1) & (pre.ask > pre.bid)].sort_values("period_end")
    two = two.assign(mid=(two.bid + two.ask) / 2)
    decision = two.scheduled_at - pd.Timedelta(minutes=minutes_before_tip)
    first = two.groupby("market_id").head(1).set_index("market_id")
    out = pd.DataFrame({"open_mid": first.mid,
                        "listed_h": (first.scheduled_at - pd.Timedelta(minutes=minutes_before_tip)
                                     - first.period_end).dt.total_seconds() / 3600})
    early = two[two.period_end <= decision - pd.Timedelta(hours=3)]
    out["mid_3h"] = early.groupby("market_id").mid.last()
    out["cum_volume"] = pre.groupby("market_id").volume.sum()
    return out.reset_index()


def load_poly_prop_prices(engine: Engine, minutes_before_tip: int = 60, max_age_hours: float = 3.0) -> pd.DataFrame:
    """Polymarket's price for the same contract (player, stat, line) at the decision time, from the fill
    tape (5-minute trade candles): the VWAP of the last bucket that closed at or before
    tip - minutes_before_tip, no older than max_age_hours. prices-history is not used: on these mostly
    empty books it is the midpoint of the spread, not a price. Also poly_vol, the shares traded in the
    window. One row per (game_id, player_id, market_kind, line)."""
    df = pd.read_sql(text("""
        SELECT m.game_id, m.player_id, m.market_kind, ceil(m.floor_strike)::int AS line,
               c.price_mean AS poly_p, c.period_end AS poly_at, c.volume
        FROM snap.exchange_market m
        JOIN game.game g ON g.id = m.game_id
        JOIN snap.exchange_candle c ON c.market_id = m.id AND c.interval_min = 5
        WHERE m.venue = 'polymarket' AND m.market_kind = ANY(:kinds) AND m.player_id IS NOT NULL
          AND c.period_end <= g.scheduled_at - make_interval(mins => :mins)
          AND c.period_end >= g.scheduled_at - make_interval(mins => :mins) - make_interval(secs => :age)
          AND c.volume > 0"""),
        engine, params={"kinds": list(STATS.values()), "mins": minutes_before_tip, "age": max_age_hours * 3600})
    df["poly_p"] = df.poly_p.astype(float).clip(0.005, 0.995)
    df["volume"] = df.volume.astype(float)
    keys = ["game_id", "player_id", "market_kind", "line"]
    vol = df.groupby(keys).volume.sum().rename("poly_vol").reset_index()
    last = df.sort_values("poly_at").drop_duplicates(keys, keep="last")[[*keys, "poly_p"]]
    return last.merge(vol, on=keys)
