"""Point-in-time team features. Every rolling statistic is computed from a team's *previous* games only
(values are shifted one game before aggregating), so a game's own result can never leak into its
features. Upcoming games are just rows without results, so live and historical features come from the
same code."""

import numpy as np
import pandas as pd

from sports_betting.ingest.resolve.nba import TEAM_GEO

EWM_HALFLIFE = 10  # games
REST_CAP = 7  # days

# Per-game efficiency/four-factor metrics aggregated into rolling features.
METRICS = ("margin", "ortg", "drtg", "net", "poss", "efg", "tov_pct", "orb_pct", "ftr",
           "opp_efg", "opp_tov_pct", "opp_orb_pct", "opp_ftr", "win")


def team_game_rows(games: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (one per team) with the team's and opponent's box stats and per-game metrics."""
    base = games[["game_id", "scheduled_at", "season", "season_type", "neutral_site", "final",
                  "home_team_id", "away_team_id", "home_abbr", "away_abbr", "home_score", "away_score"]]
    home = base.assign(team_id=base.home_team_id, opp_id=base.away_team_id, is_home=True,
                       pts=base.home_score, opp_pts=base.away_score)
    away = base.assign(team_id=base.away_team_id, opp_id=base.home_team_id, is_home=False,
                       pts=base.away_score, opp_pts=base.home_score)
    rows = pd.concat([home, away], ignore_index=True)
    rows["site_abbr"] = rows["home_abbr"]  # where the game is played (neutral sites approximated)

    stats = [c for c in boxes.columns if c not in ("game_id", "team_id", "source", "pts")]
    own = boxes[["game_id", "team_id", *stats]]
    opp = own.rename(columns={"team_id": "opp_id", **{c: f"o_{c}" for c in stats}})
    rows = rows.merge(own, on=["game_id", "team_id"], how="left").merge(opp, on=["game_id", "opp_id"], how="left")

    def poss(fga, oreb, tov, fta):
        return fga - oreb + tov + 0.44 * fta

    rows["poss"] = 0.5 * (poss(rows.fga, rows.oreb, rows.tov, rows.fta) + poss(rows.o_fga, rows.o_oreb, rows.o_tov, rows.o_fta))
    rows["margin"] = rows.pts - rows.opp_pts
    rows["win"] = (rows.margin > 0).astype(float)
    rows["ortg"] = 100 * rows.pts / rows.poss
    rows["drtg"] = 100 * rows.opp_pts / rows.poss
    rows["net"] = rows.ortg - rows.drtg
    rows["efg"] = (rows.fgm + 0.5 * rows.fg3m) / rows.fga
    rows["tov_pct"] = rows.tov / rows.poss
    rows["orb_pct"] = rows.oreb / (rows.oreb + rows.o_dreb)
    rows["ftr"] = rows.ftm / rows.fga
    rows["opp_efg"] = (rows.o_fgm + 0.5 * rows.o_fg3m) / rows.o_fga
    rows["opp_tov_pct"] = rows.o_tov / rows.poss
    rows["opp_orb_pct"] = rows.o_oreb / (rows.o_oreb + rows.dreb)
    rows["opp_ftr"] = rows.o_ftm / rows.o_fga
    # Unfinished games have no outcome; box-derived metrics are NaN for them already.
    rows.loc[~rows.final, ["margin", "win"]] = np.nan
    return rows.sort_values(["team_id", "scheduled_at", "game_id"]).reset_index(drop=True)


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def rolling_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Adds pre-game features to each team-game row. rows must be sorted by team, time."""
    out = rows.copy()
    by_team = out.groupby("team_id", sort=False)
    by_team_season = out.groupby(["team_id", "season"], sort=False)

    for m in METRICS:
        prev = by_team[m].shift(1)
        out[f"ewm_{m}"] = prev.groupby(out.team_id).transform(
            lambda s: s.ewm(halflife=EWM_HALFLIFE, ignore_na=True).mean())
        prev_s = by_team_season[m].shift(1)
        out[f"std_{m}"] = prev_s.groupby([out.team_id, out.season]).transform(lambda s: s.expanding().mean())

    out["last5_margin"] = by_team["margin"].shift(1).groupby(out.team_id).transform(
        lambda s: s.rolling(5, min_periods=1).mean())
    out["games_played"] = by_team_season.cumcount()  # games before this one in the season

    # Home/away split of season-to-date net rating (shrunk later by the model via games counts).
    for venue, flag in (("home", True), ("away", False)):
        at_venue = out.is_home == flag
        net = out["net"].where(at_venue)
        cnt = at_venue.astype(float).where(out["net"].notna(), 0.0)
        s_sum = net.fillna(0).groupby([out.team_id, out.season]).cumsum() - net.fillna(0)
        s_cnt = cnt.groupby([out.team_id, out.season]).cumsum() - cnt
        out[f"std_net_{venue}"] = s_sum / s_cnt.replace(0, np.nan)
        out[f"games_{venue}"] = s_cnt

    # Schedule: rest, density, travel, time zones, altitude.
    et_day = out.scheduled_at.dt.tz_convert("America/New_York").dt.normalize()
    prev_day = et_day.groupby(out.team_id).shift(1)
    out["rest_days"] = ((et_day - prev_day).dt.days - 1).clip(upper=REST_CAP).fillna(REST_CAP)
    out["b2b"] = (out.rest_days == 0).astype(float)
    days = (et_day - et_day.min()).dt.days.to_numpy()
    for window in (4, 6):  # games already played in the previous N-1 days
        counts = np.zeros(len(out))
        for idx in out.groupby("team_id", sort=False).indices.values():
            d = days[idx]
            counts[idx] = np.arange(len(d)) - np.searchsorted(d, d - (window - 1), side="left")
        out[f"games_last{window}d"] = counts
    geo = pd.DataFrame.from_dict(TEAM_GEO, orient="index", columns=["lat", "lon", "utc", "elev"])
    site = geo.reindex(out.site_abbr).reset_index(drop=True)
    prev_site = site.groupby(out.team_id.to_numpy()).shift(1)
    out["travel_km"] = _haversine_km(prev_site.lat, prev_site.lon, site.lat, site.lon).fillna(0.0).to_numpy()
    out["tz_shift"] = (site.utc - prev_site.utc).abs().fillna(0.0).to_numpy()
    out["site_elev"] = site.elev.to_numpy()

    # Parity guard: a team's previous game must be final, otherwise live features would silently skip it.
    out["prev_final"] = by_team["final"].shift(1).fillna(True).astype(bool)
    return out


TEAM_FEATURES = (
    *(f"ewm_{m}" for m in METRICS), *(f"std_{m}" for m in METRICS), "last5_margin", "games_played",
    "std_net_home", "std_net_away", "games_home", "games_away", "rest_days", "b2b", "games_last4d",
    "games_last6d", "travel_km", "tz_shift",
)
