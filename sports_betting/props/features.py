"""Pre-game player state for prop models.

`player_state` computes, after each game a player played, the running form (EWM minutes, EWM per-minute
rates). `state_before` then attaches to each target (player, tip time) the state from the player's last game that
tipped *strictly before* that time. That join is the single lookahead guard: a target never sees its own
game or anything after it, whether it is a historical row or a live prop tonight.
"""

import pandas as pd

from sports_betting.props.data import STATS

M_HALFLIFE = 5.0  # games; roles and minutes change quickly
M_SHORT_HALFLIFE = 2.0  # games; the latest role change (minutes trend = short vs long)
RATE_HALFLIFE = 15.0  # games; per-minute production is more stable

STATE_COLS = ["n_games", "m_proj", "m_short", *(f"rate_{s}" for s in STATS), "last_game_at"]


def player_state(pg: pd.DataFrame) -> pd.DataFrame:
    """One row per (player, game played): form *including* that game, stamped with its tip time."""
    pg = pg.sort_values(["player_id", "scheduled_at", "game_id"])
    grp = pg.groupby("player_id", sort=False)
    out = pg[["player_id", "game_id", "scheduled_at"]].copy()
    out["n_games"] = grp.cumcount() + 1
    out["m_proj"] = grp.minutes.transform(lambda x: x.ewm(halflife=M_HALFLIFE).mean())
    out["m_short"] = grp.minutes.transform(lambda x: x.ewm(halflife=M_SHORT_HALFLIFE).mean())
    w_min = grp.minutes.transform(lambda x: x.ewm(halflife=RATE_HALFLIFE).mean())
    for s in STATS:
        # ratio of equally-weighted EWMs = minute-weighted per-minute rate (cameos barely move it)
        out[f"rate_{s}"] = grp[s].transform(lambda x: x.ewm(halflife=RATE_HALFLIFE).mean()) / w_min
    out["last_game_at"] = out.scheduled_at
    out["last_team_id"] = pg.team_id
    return out.rename(columns={"scheduled_at": "state_at"}).drop(columns=["game_id"])


def state_before(targets: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    """Attach to each target row (needs player_id, scheduled_at) the player's latest state from a game that
    tipped strictly before the target's tip. Rows without any prior game get NaN features."""
    t = targets.reset_index(drop=True).assign(_row=lambda d: range(len(d))).sort_values("scheduled_at")
    st = state.sort_values("state_at")
    m = pd.merge_asof(t, st, left_on="scheduled_at", right_on="state_at", by="player_id",
                      allow_exact_matches=False, direction="backward")
    m["rest_days"] = (m.scheduled_at - m.last_game_at).dt.total_seconds() / 86400
    return m.sort_values("_row").drop(columns=["_row", "state_at"]).reset_index(drop=True)
