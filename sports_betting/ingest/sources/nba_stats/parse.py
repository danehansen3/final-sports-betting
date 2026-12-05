from datetime import date
from typing import Any


def rows(data: dict) -> list[dict[str, Any]]:
    """resultSets[0] as a list of dicts keyed by column header."""
    rs = data["resultSets"][0]
    return [dict(zip(rs["headers"], r, strict=True)) for r in rs["rowSet"]]


def is_home(matchup: str) -> bool:
    """'BOS vs. CLE' -> True (BOS at home); 'BOS @ CLE' -> False."""
    return " vs. " in matchup


def game_date(value: str) -> date:
    return date.fromisoformat(value[:10])


BOX_COLS = {
    "PTS": "pts", "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a", "FTM": "ftm", "FTA": "fta",
    "OREB": "oreb", "DREB": "dreb", "REB": "reb", "AST": "ast", "STL": "stl", "BLK": "blk", "TOV": "tov",
    "PF": "pf",
}


def box(row: dict) -> dict:
    return {col: (int(row[k]) if row.get(k) is not None else None) for k, col in BOX_COLS.items()}
