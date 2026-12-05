"""Margin-of-victory Elo (FiveThirtyEight NBA parameters). Games are processed in tip-off order and
each game is assigned the ratings *before* it is played, so no game ever sees its own result."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    home_adv: float = 100.0
    mean: float = 1505.0
    season_carry: float = 0.75  # fraction of a rating kept at a season boundary


def win_prob(elo_diff: np.ndarray | float) -> np.ndarray | float:
    """P(team A wins) given elo_A - elo_B (home advantage already included)."""
    return 1.0 / (1.0 + 10 ** (-np.asarray(elo_diff) / 400.0))


def mov_multiplier(margin: float, elo_diff_winner: float) -> float:
    return ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)


def compute_elo(games: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """games: game_id, scheduled_at, season, home_team_id, away_team_id, neutral_site, final, scores.
    Returns game_id, elo_home, elo_away, elo_p_home (pre-game). Unfinished games get pre-game
    ratings too but don't update them."""
    ratings: dict[int, float] = {}
    season_of: dict[int, int] = {}
    out = []
    g = games.sort_values(["scheduled_at", "game_id"])
    for row in g.itertuples(index=False):
        for team in (row.home_team_id, row.away_team_id):
            if team not in ratings:
                ratings[team] = params.mean
            elif season_of.get(team) != row.season:  # first game of a new season: regress to mean
                ratings[team] = params.mean + params.season_carry * (ratings[team] - params.mean)
            season_of[team] = row.season
        rh, ra = ratings[row.home_team_id], ratings[row.away_team_id]
        hca = 0.0 if row.neutral_site else params.home_adv
        p_home = float(win_prob(rh + hca - ra))
        out.append((row.game_id, rh, ra, p_home))
        if row.final and pd.notna(row.home_score) and pd.notna(row.away_score):
            margin = float(row.home_score - row.away_score)
            home_won = margin > 0
            winner_diff = (rh + hca - ra) if home_won else (ra - rh - hca)
            shift = params.k * mov_multiplier(margin, winner_diff) * ((1.0 if home_won else 0.0) - p_home)
            ratings[row.home_team_id] = rh + shift
            ratings[row.away_team_id] = ra - shift
    return pd.DataFrame(out, columns=["game_id", "elo_home", "elo_away", "elo_p_home"])
