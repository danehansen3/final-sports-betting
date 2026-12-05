"""ESPN's public (undocumented) JSON API. Parameterized by sport/league so any ESPN league works:
('basketball', 'nba'), ('football', 'nfl'), ('hockey', 'nhl'), ('baseball', 'mlb'), ..."""

from datetime import date

from sports_betting.ingest.pipeline import Fetched, Pipeline

SITE = "https://site.api.espn.com/apis/site/v2/sports"
SITE_WEB = "https://site.web.api.espn.com/apis/site/v2/sports"
CORE = "https://sports.core.api.espn.com/v2/sports"


class EspnClient:
    source = "espn"

    def __init__(self, pipeline: Pipeline, sport: str, league: str):
        self.p, self.sport, self.league = pipeline, sport, league
        self._ctx = {"sport": sport, "league": league}

    def _site(self, path: str) -> str:
        return f"{SITE}/{self.sport}/{self.league}/{path}"

    def _core_event(self, event_id: str, path: str = "") -> str:
        return f"{CORE}/{self.sport}/leagues/{self.league}/events/{event_id}/competitions/{event_id}/odds{path}"

    def scoreboard(self, day: date) -> Fetched | None:
        return self.p.fetch(self.source, "scoreboard", self._site("scoreboard"),
                            {"dates": day.strftime("%Y%m%d"), "limit": 200}, self._ctx)

    def roster(self, espn_team_id: str | int) -> Fetched | None:
        return self.p.fetch(self.source, "roster", self._site(f"teams/{espn_team_id}/roster"),
                            ctx={**self._ctx, "espn_team_id": str(espn_team_id)})

    def injuries(self) -> Fetched | None:
        return self.p.fetch(self.source, "injuries", self._site("injuries"), ctx=self._ctx)

    def summary(self, event_id: str) -> Fetched | None:
        return self.p.fetch(self.source, "summary", f"{SITE_WEB}/{self.sport}/{self.league}/summary",
                            {"event": event_id}, {**self._ctx, "event_id": event_id})

    def odds(self, event_id: str) -> Fetched | None:
        return self.p.fetch(self.source, "odds", self._core_event(event_id), {"limit": 100},
                            {**self._ctx, "event_id": event_id}, ok_statuses=frozenset({200, 404}))

    def odds_history(self, event_id: str) -> Fetched | None:
        """Same endpoint as odds(), loaded into game.book_line instead of snapshots (finished games)."""
        return self.p.fetch(self.source, "odds_history", self._core_event(event_id), {"limit": 100},
                            {**self._ctx, "event_id": event_id}, ok_statuses=frozenset({200, 404}))

    def prop_bets(self, event_id: str, provider_id: int = 100) -> Fetched | None:
        """404 means no props posted (yet, or anymore: ESPN drops them after the game)."""
        return self.p.fetch(self.source, "prop_bets", self._core_event(event_id, f"/{provider_id}/propBets"),
                            {"limit": 1000}, {**self._ctx, "event_id": event_id, "provider_id": provider_id},
                            ok_statuses=frozenset({200, 404}))
