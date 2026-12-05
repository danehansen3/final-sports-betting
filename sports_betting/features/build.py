"""Game-level feature matrix: one row per game, home-perspective. The single entry point used by
training, walk-forward backtests and live prediction."""

from dataclasses import dataclass
from datetime import datetime

import pandas as pd
from sqlalchemy import Engine

from sports_betting.features import data, players
from sports_betting.features.elo import compute_elo
from sports_betting.features.team import TEAM_FEATURES, rolling_features, team_game_rows

# Matchup features: home-minus-away differences of these team features.
DIFF_FEATURES = (
    "ewm_net", "ewm_ortg", "ewm_drtg", "ewm_margin", "ewm_win", "ewm_efg", "ewm_tov_pct", "ewm_orb_pct",
    "ewm_ftr", "ewm_opp_efg", "ewm_opp_tov_pct", "ewm_opp_orb_pct", "ewm_opp_ftr", "ewm_poss",
    "std_net", "std_margin", "std_win", "last5_margin", "rest_days", "b2b", "games_last4d", "games_last6d",
    "travel_km", "tz_shift",
)


@dataclass
class FeatureFrame:
    games: pd.DataFrame  # one row per game: ids, target, all features
    feature_cols: list[str]


def build_from_frames(games: pd.DataFrame, boxes: pd.DataFrame, market: pd.DataFrame | None = None,
                      pbox: pd.DataFrame | None = None, out_prob: dict[int, float] | None = None) -> FeatureFrame:
    rows = rolling_features(team_game_rows(games, boxes))
    keep = ["game_id", "team_id", *TEAM_FEATURES, "prev_final", "site_elev"]
    home = rows[rows.is_home][keep].rename(columns={c: f"h_{c}" for c in keep if c != "game_id"})
    away = rows[~rows.is_home][keep].rename(columns={c: f"a_{c}" for c in keep if c != "game_id"})

    g = games.merge(home, on="game_id").merge(away, on="game_id").merge(compute_elo(games), on="game_id")
    derived = {f"d_{c}": g[f"h_{c}"] - g[f"a_{c}"] for c in DIFF_FEATURES}
    derived.update({
        "elo_diff": g.elo_home - g.elo_away,
        "home_court": (~g.neutral_site).astype(float),
        "playoffs": (g.season_type == 3).astype(float),
        "away_altitude": (g.h_site_elev > 1000).astype(float),  # visiting Denver/Utah
        "h_split_edge": g.h_std_net_home - g.h_std_net_away,  # how much better the home team is at home
        "a_split_edge": g.a_std_net_away - g.a_std_net_home,
        "prev_final": g.h_prev_final & g.a_prev_final,
        "y": (g.home_score > g.away_score).astype(float).where(g.final),
    })
    g = pd.concat([g, pd.DataFrame(derived, index=g.index)], axis=1)

    # Market prior at decision time: exchange consensus (Polymarket) where it exists, else the sportsbook
    # close. Kalshi is kept separately and never used as its own benchmark.
    g = g.assign(market_p_home=float("nan"), market_book=None, polymarket_p_home=float("nan"),
                 kalshi_p_home=float("nan"))
    if market is not None and not market.empty:
        g = g.drop(columns=[c for c in market.columns if c != "game_id" and c in g]).merge(market, on="game_id", how="left")
        book = g.pop("book_p_home") if "book_p_home" in g else pd.Series(float("nan"), index=g.index)
        g["market_p_home"] = g["polymarket_p_home"].fillna(book)
        g["market_source"] = g["polymarket_p_home"].notna().map({True: "polymarket", False: "book"}).where(
            g["market_p_home"].notna())

    extra_cols: list[str] = []
    if pbox is not None and not pbox.empty:
        avail = players.game_level(games, players.availability_features(games, pbox, out_prob))
        g = g.merge(avail, on="game_id", how="left")
        extra_cols = players.GAME_FEATURES

    feature_cols = [
        "elo_diff", "elo_p_home", "home_court", "playoffs", "away_altitude",
        *(f"d_{c}" for c in DIFF_FEATURES),
        "h_ewm_net", "a_ewm_net", "h_games_played", "a_games_played",
        "h_std_net_home", "a_std_net_away", "h_split_edge", "a_split_edge", "h_games_home", "a_games_away",
        "h_b2b", "a_b2b", "h_rest_days", "a_rest_days", "a_travel_km", "a_tz_shift",
        *extra_cols,
    ]
    return FeatureFrame(g.sort_values(["scheduled_at", "game_id"]).reset_index(drop=True), feature_cols)


def build_features(engine: Engine, as_of: datetime | None = None,
                   box_sources: tuple[str, ...] = ("nba_stats", "espn"), with_market: bool = True) -> FeatureFrame:
    """Load from the DB and build. With `as_of`, results of games tipping at/after as_of are hidden,
    reproducing exactly what was knowable then (used by parity tests and point-in-time replays)."""
    games = data.load_games(engine)
    boxes = data.load_team_boxes(engine, box_sources)
    pbox = players.load_player_boxes(engine, box_sources)
    if as_of is not None:
        games, boxes = hide_after(games, boxes, as_of)
        pbox = pbox[pbox.game_id.isin(boxes.game_id)]
    market = None
    if with_market:
        market = data.load_market_probs(engine).rename(columns={"market_p_home": "book_p_home"})
        for venue in ("polymarket", "kalshi"):
            market = market.merge(data.load_exchange_probs(engine, venue), on="game_id", how="outer")
    out_prob = players.load_injury_status(engine)  # only affects games that aren't final (live)
    return build_from_frames(games, boxes, market, pbox, out_prob)


def hide_after(games: pd.DataFrame, boxes: pd.DataFrame, as_of: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make every game at/after as_of look unplayed."""
    later = games.scheduled_at >= pd.Timestamp(as_of)
    games = games.copy()
    games.loc[later, ["home_score", "away_score"]] = None
    games.loc[later, "final"] = False
    games.loc[later, "state"] = "pre"
    boxes = boxes[~boxes.game_id.isin(games.loc[later, "game_id"])]
    return games, boxes
