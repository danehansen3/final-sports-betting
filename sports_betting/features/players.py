"""Player availability features: how much of a team's usual production is (un)available for a game.

One chronological pass over all games (like Elo). For each team-game we read each player's *pre-game*
state, emit features, then update the state with that game's box score, so a game never sees itself.

  value_i     = EWM(Game Score per minute) x EWM(minutes)   ~ a player's usual contribution
  rotation    = players who played for the team in any of its previous ROTATION_GAMES games
  available   = historical (final) games: players who actually played
                live (unplayed) games: rotation minus players listed Out (Questionable counts half)

Historical availability uses who actually played; live uses the injury report. The two differ slightly
(late scratches), which is the one known parity gap; it shrinks as injury-report history accumulates.
"""

from collections import defaultdict, deque
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import Engine, text

ROTATION_GAMES = 5
V_HALFLIFE = 15.0  # games, per-minute production
M_HALFLIFE = 5.0  # games, minutes (roles change faster)
OUT_STATUSES = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.5, "Day-To-Day": 0.25}


def load_player_boxes(engine: Engine, sources: tuple[str, ...] = ("nba_stats", "espn")) -> pd.DataFrame:
    order = " ".join(f"WHEN '{s}' THEN {i}" for i, s in enumerate(sources))
    sql = text(f"""
        SELECT DISTINCT ON (game_id, player_id) game_id, player_id, team_id, minutes, pts, fgm, fga, ftm, fta,
               oreb, dreb, ast, stl, blk, tov, pf
        FROM game.player_box
        WHERE source = ANY(:sources) AND NOT did_not_play AND minutes > 0
        ORDER BY game_id, player_id, CASE source {order} END""")
    df = pd.read_sql(sql, engine, params={"sources": list(sources)})
    df["minutes"] = df["minutes"].astype(float)
    df["gmsc"] = (df.pts + 0.4 * df.fgm - 0.7 * df.fga - 0.4 * (df.fta - df.ftm) + 0.7 * df.oreb + 0.3 * df.dreb
                  + df.stl + 0.7 * df.ast + 0.7 * df.blk - 0.4 * df.pf - df.tov)
    return df


def load_injury_status(engine: Engine, league: str = "nba") -> dict[int, float]:
    """Latest injury-report status per player as an 'out probability' (live use only)."""
    sql = text("""
        SELECT DISTINCT ON (player_id) player_id, status FROM snap.injury_snapshot
        WHERE source = :source ORDER BY player_id, observed_at DESC""")
    df = pd.read_sql(sql, engine, params={"source": f"espn:{league}"})
    return {int(r.player_id): OUT_STATUSES.get(r.status, 0.0) for r in df.itertuples() if r.status}


@dataclass
class _PlayerState:
    v: float = 0.0  # EWM game score per minute
    m: float = 0.0  # EWM minutes
    w_v: float = 0.0  # EWM normalizers (bias correction for players with few games)
    w_m: float = 0.0

    @property
    def value(self) -> float:
        if self.w_v == 0 or self.w_m == 0:
            return 0.0
        return (self.v / self.w_v) * min(self.m / self.w_m, 48.0)

    def update(self, gmsc: float, minutes: float) -> None:
        av, am = 0.5 ** (1 / V_HALFLIFE), 0.5 ** (1 / M_HALFLIFE)
        # weight per-minute production by minutes so 2-minute cameos don't swing it
        self.v = av * self.v + gmsc
        self.w_v = av * self.w_v + minutes
        self.m = am * self.m + minutes
        self.w_m = am * self.w_m + 1.0


FEATURES = ("rot_value", "avail_value", "missing_value", "missing_share", "top_missing", "n_missing")


def availability_features(games: pd.DataFrame, pbox: pd.DataFrame,
                          out_prob: dict[int, float] | None = None) -> pd.DataFrame:
    """Returns one row per (game_id, team_id) with FEATURES. `out_prob` (player -> P(out)) is applied to
    games that aren't final (live); historical games use the actual box score."""
    out_prob = out_prob or {}
    # game -> team -> [(player, gmsc, minutes)], built once (row lookups in the loop are the slow part)
    by_game: dict[int, dict[int, list[tuple[int, float, float]]]] = defaultdict(lambda: defaultdict(list))
    for gid, tid, pid, gs, mins in zip(pbox.game_id, pbox.team_id, pbox.player_id, pbox.gmsc, pbox.minutes,
                                       strict=True):
        by_game[gid][tid].append((pid, float(gs), float(mins)))
    state: dict[int, _PlayerState] = defaultdict(_PlayerState)
    recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=ROTATION_GAMES))
    rows = []
    for g in games.sort_values(["scheduled_at", "game_id"]).itertuples(index=False):
        box = by_game.get(g.game_id)
        for team in (g.home_team_id, g.away_team_id):
            rotation = set().union(*recent[team]) if recent[team] else set()
            if g.final and box is not None:
                avail_w = {p: 1.0 for p, _, _ in box.get(team, ())}
            else:
                avail_w = {p: 1.0 - out_prob.get(p, 0.0) for p in rotation}
            rot_vals = {p: state[p].value for p in rotation}
            rot_value = sum(rot_vals.values())
            avail_value = sum(state[p].value * w for p, w in avail_w.items())
            missing = {p: v * (1.0 - avail_w.get(p, 0.0)) for p, v in rot_vals.items()}
            missing_value = sum(missing.values())
            rows.append((g.game_id, team, rot_value, avail_value, missing_value,
                         missing_value / rot_value if rot_value > 0 else 0.0,
                         max(missing.values(), default=0.0), float(sum(1 for v in missing.values() if v > 0))))
        if g.final and box is not None:  # update after both teams' features are emitted
            for team in (g.home_team_id, g.away_team_id):
                lines = box.get(team, ())
                for pid, gs, mins in lines:
                    state[pid].update(gs, mins)
                recent[team].append({pid for pid, _, _ in lines})
    return pd.DataFrame(rows, columns=["game_id", "team_id", *FEATURES])


def game_level(games: pd.DataFrame, avail: pd.DataFrame) -> pd.DataFrame:
    """Home/away columns plus home-minus-away differences, one row per game."""
    h = games[["game_id", "home_team_id"]].merge(avail, left_on=["game_id", "home_team_id"],
                                                 right_on=["game_id", "team_id"])
    a = games[["game_id", "away_team_id"]].merge(avail, left_on=["game_id", "away_team_id"],
                                                 right_on=["game_id", "team_id"])
    out = h[["game_id"]].copy()
    for f in FEATURES:
        out[f"h_{f}"] = h[f].to_numpy()
        out[f"a_{f}"] = a.set_index("game_id").loc[h.game_id, f].to_numpy()
        out[f"d_{f}"] = out[f"h_{f}"] - out[f"a_{f}"]
    return out


GAME_FEATURES = [f"{p}_{f}" for f in ("avail_value", "missing_value", "missing_share", "top_missing")
                 for p in ("d", "h", "a")] + ["d_rot_value"]
