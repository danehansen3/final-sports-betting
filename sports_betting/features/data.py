"""Loaders from the ingest DB into DataFrames. The only place the modeling code touches SQL, so the
backtest and the live path read exactly the same tables with exactly the same filters."""

import pandas as pd
from sqlalchemy import Engine, text

BOX_COLS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf")
GAME_TYPES = (2, 3, 5)  # regular season, postseason, play-in
FINAL = "STATUS_FINAL"


def load_games(engine: Engine, league: str = "nba") -> pd.DataFrame:
    """All regular/post/play-in games, finished or upcoming. Postponed/canceled games are dropped."""
    sql = text("""
        SELECT g.id AS game_id, g.scheduled_at, s.year AS season, s.season_type, g.neutral_site,
               g.home_team_id, g.away_team_id, h.abbr AS home_abbr, a.abbr AS away_abbr,
               g.state, g.status_name, g.home_score, g.away_score
        FROM game.game g
        JOIN ref.season s ON s.id = g.season_id
        JOIN ref.league l ON l.id = g.league_id
        JOIN ref.team h ON h.id = g.home_team_id
        JOIN ref.team a ON a.id = g.away_team_id
        WHERE l.code = :league AND s.season_type = ANY(:types)
          AND g.status_name NOT IN ('STATUS_POSTPONED', 'STATUS_CANCELED')
        ORDER BY g.scheduled_at, g.id""")
    df = pd.read_sql(sql, engine, params={"league": league, "types": list(GAME_TYPES)})
    df["scheduled_at"] = pd.to_datetime(df["scheduled_at"], utc=True)
    df["final"] = df["status_name"] == FINAL
    return df


def load_team_boxes(engine: Engine, sources: tuple[str, ...] = ("nba_stats", "espn")) -> pd.DataFrame:
    """One box per (game, team), taking the first available source in `sources` order."""
    order = " ".join(f"WHEN '{s}' THEN {i}" for i, s in enumerate(sources))
    sql = text(f"""
        SELECT DISTINCT ON (game_id, team_id) game_id, team_id, source, {", ".join(BOX_COLS)}
        FROM game.team_box WHERE source = ANY(:sources)
        ORDER BY game_id, team_id, CASE source {order} END""")
    return pd.read_sql(sql, engine, params={"sources": list(sources)})


# Sportsbook preference for the market prior: sharpest first.
BOOK_PRIORITY = ("PinnacleSports.com", "Pinnacle", "consensus", "DraftKings", "Draft Kings")


def load_market_probs(engine: Engine) -> pd.DataFrame:
    """No-vig home win probability from the best available book's pre-game moneyline
    (close if labeled, else the last listed number). One row per game."""
    sql = text("""
        SELECT game_id, book, phase, selection, price_american
        FROM game.book_line
        WHERE market = 'ml' AND phase IN ('close', 'last') AND price_american IS NOT NULL""")
    lines = pd.read_sql(sql, engine)
    if lines.empty:
        return pd.DataFrame(columns=["game_id", "market_p_home", "market_book"])
    wide = lines.pivot_table(index=["game_id", "book", "phase"], columns="selection",
                             values="price_american", aggfunc="first").reset_index()
    wide = wide.dropna(subset=["home", "away"])
    wide["p_home_raw"] = american_to_prob(wide["home"])
    wide["p_away_raw"] = american_to_prob(wide["away"])
    wide["market_p_home"] = wide["p_home_raw"] / (wide["p_home_raw"] + wide["p_away_raw"])
    rank = {b: i for i, b in enumerate(BOOK_PRIORITY)}
    wide["book_rank"] = wide["book"].map(rank).fillna(len(rank))
    wide["phase_rank"] = (wide["phase"] != "close").astype(int)
    best = wide.sort_values(["game_id", "book_rank", "phase_rank"]).drop_duplicates("game_id")
    return best.rename(columns={"book": "market_book"})[["game_id", "market_p_home", "market_book"]]


def american_to_prob(american: pd.Series) -> pd.Series:
    """Implied probability including vig: -150 -> 0.6, +150 -> 0.4."""
    a = american.astype(float)
    return (-a / (-a + 100.0)).where(a < 0, 100.0 / (a + 100.0))


def american_to_decimal(american: pd.Series) -> pd.Series:
    a = american.astype(float)
    return (1 + a / 100.0).where(a > 0, 1 + 100.0 / a.abs())
