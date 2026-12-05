"""stats.nba.com via the nba_api library (it supplies the request headers the site requires).
Responses still go through Pipeline.record, so they are archived, logged and replayable like any source."""

import logging
import time

from sports_betting.common.timeutil import utcnow
from sports_betting.ingest.pipeline import Fetched, Pipeline

log = logging.getLogger(__name__)

SEASON_TYPES = ("Regular Season", "PlayIn", "Playoffs")


def season_label(espn_year: int) -> str:
    """ESPN season year (year the season ends) -> NBA label: 2009 -> '2008-09'."""
    return f"{espn_year - 1}-{espn_year % 100:02d}"


class NbaStatsClient:
    source = "nba_stats"

    def __init__(self, pipeline: Pipeline, min_interval: float = 1.5, max_attempts: int = 4):
        self.p, self.min_interval, self.max_attempts = pipeline, min_interval, max_attempts
        self._last = 0.0

    def game_log(self, espn_year: int, season_type: str, kind: str) -> Fetched | None:
        """League-wide game log for one season/type. kind: 'T' (team rows) or 'P' (player rows)."""
        from nba_api.stats.endpoints import leaguegamelog

        season = season_label(espn_year)
        endpoint = "team_game_log" if kind == "T" else "player_game_log"
        query = {"Season": season, "SeasonType": season_type, "PlayerOrTeam": kind}
        ctx = {"sport": "basketball", "league": "nba", "espn_year": espn_year, "season_type": season_type}
        for attempt in range(1, self.max_attempts + 1):
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            fetched_at, t0 = utcnow(), time.monotonic()
            try:
                ep = leaguegamelog.LeagueGameLog(season=season, season_type_all_star=season_type,
                                                 player_or_team_abbreviation=kind, timeout=90)
                body = ep.get_json().encode()
            except Exception as e:  # nba_api surfaces requests' timeouts/connection errors
                if attempt == self.max_attempts:
                    raise
                log.warning("nba_stats %s %s %s failed (%s); retry %d", season, season_type, kind, e, attempt)
                time.sleep(min(10 * attempt, 60))
                continue
            url = getattr(ep.nba_response, "_url", "https://stats.nba.com/stats/leaguegamelog")
            return self.p.record(self.source, endpoint, url, query, ctx, 200, body, fetched_at,
                                 int((time.monotonic() - t0) * 1000))
        return None
