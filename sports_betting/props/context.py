"""Game context for prop models, all known before tip.

  * Pace / scoring environment and blowout risk: DraftKings *opening* total and spread (posted the day
    before; the close can move in the last hour, so it isn't used).
  * Opponent defense per stat: how much of each stat the opponent's opponents produced per 240 player-
    minutes, EWM over the opponent's previous games, relative to the league's trailing average.
  * Home / rest.
Attached with the same strictly-before as-of join as player state.
"""

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from sports_betting.props.data import STATS

DEF_HALFLIFE = 15.0  # games
LEAGUE_HALFLIFE = 300.0  # team-games (~ a month of league play)


def load_games(engine: Engine) -> pd.DataFrame:
    df = pd.read_sql(text("""
        SELECT g.id AS game_id, g.scheduled_at, g.home_team_id, g.away_team_id
        FROM game.game g WHERE g.status_name NOT IN ('STATUS_POSTPONED', 'STATUS_CANCELED')"""), engine)
    df["scheduled_at"] = pd.to_datetime(df.scheduled_at, utc=True)
    return df


def load_open_lines(engine: Engine, book: str = "DraftKings") -> pd.DataFrame:
    """game_id, total (points), home_spread (home team's line; negative = home favored)."""
    df = pd.read_sql(text("""
        SELECT game_id, market, selection, line FROM game.book_line
        WHERE book = :book AND phase = 'open' AND market IN ('total', 'spread') AND line IS NOT NULL
          AND selection IN ('over', 'home')"""), engine, params={"book": book})
    w = df.pivot_table(index="game_id", columns="market", values="line", aggfunc="first")
    w = w.rename(columns={"total": "total", "spread": "home_spread"}).reset_index()
    for c in ("total", "home_spread"):
        if c not in w:
            w[c] = np.nan
        w[c] = w[c].astype(float)
    return w[["game_id", "total", "home_spread"]]


def team_defense_state(pg: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per (team, game it played): EWM of opponents' per-240-minute production, *including* that game,
    relative to the league's trailing mean. Join with def_before (strictly-before)."""
    allowed = pg.groupby(["game_id", "team_id"])[["minutes", *STATS]].sum().reset_index()
    g = games.set_index("game_id")
    allowed["defender"] = np.where(allowed.team_id.to_numpy() == g.loc[allowed.game_id, "home_team_id"].to_numpy(),
                                   g.loc[allowed.game_id, "away_team_id"].to_numpy(),
                                   g.loc[allowed.game_id, "home_team_id"].to_numpy())
    allowed["scheduled_at"] = g.loc[allowed.game_id, "scheduled_at"].to_numpy()
    allowed = allowed.sort_values(["scheduled_at", "game_id"])
    for s in STATS:
        allowed[f"per240_{s}"] = allowed[s] / allowed.minutes * 240
    out = allowed[["defender", "game_id", "scheduled_at"]].rename(columns={"defender": "team_id"}).copy()
    grp = allowed.groupby("defender", sort=False)
    for s in STATS:
        team = grp[f"per240_{s}"].transform(lambda x: x.ewm(halflife=DEF_HALFLIFE).mean())
        league = allowed[f"per240_{s}"].ewm(halflife=LEAGUE_HALFLIFE).mean()
        out[f"opp_def_{s}"] = np.log(np.clip(team / league, 0.2, 5.0))
    out["def_games"] = grp.cumcount() + 1
    return out.rename(columns={"scheduled_at": "def_at"}).drop(columns="game_id")


def attach_context(rows: pd.DataFrame, games: pd.DataFrame, lines: pd.DataFrame,
                   defense: pd.DataFrame) -> pd.DataFrame:
    """rows need game_id, team_id (the player's team), scheduled_at. Adds home, opp_team_id, total,
    team_spread, implied_team_pts, abs_spread, opp_def_<stat>."""
    r = rows.drop(columns=[c for c in ("home_team_id", "away_team_id") if c in rows]).merge(
        games[["game_id", "home_team_id", "away_team_id"]], on="game_id", how="left").merge(lines, on="game_id", how="left")
    r["home"] = (r.team_id == r.home_team_id).astype(float)
    r["opp_team_id"] = np.where(r.home == 1, r.away_team_id, r.home_team_id)
    r["team_spread"] = np.where(r.home == 1, r.home_spread, -r.home_spread)
    r["implied_team_pts"] = r.total / 2 - r.team_spread / 2
    r["abs_spread"] = r.team_spread.abs()
    t = r.assign(_row=np.arange(len(r))).sort_values("scheduled_at")
    t["opp_team_id"] = t.opp_team_id.astype("int64")
    d = defense.sort_values("def_at").rename(columns={"team_id": "opp_team_id"})
    m = pd.merge_asof(t, d, left_on="scheduled_at", right_on="def_at", by="opp_team_id",
                      allow_exact_matches=False, direction="backward")
    return m.sort_values("_row").drop(columns=["_row", "def_at", "home_team_id", "away_team_id"]).reset_index(drop=True)
