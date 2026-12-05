"""Polymarket public market data (no auth). Read-only: used as the consensus price, not traded."""

from collections.abc import Iterator

from sports_betting.ingest.pipeline import Fetched, Pipeline

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
NBA_GAMES_SERIES = 10345
TRADE_BUCKET_MIN = 5  # trades are stored as 5-minute candles (interval_min=5) next to the hourly history  # gamma /sports -> sport 'nba' -> series


class PolymarketClient:
    source = "polymarket"

    def __init__(self, pipeline: Pipeline, sport: str, league: str, series_id: int = NBA_GAMES_SERIES):
        self.p, self.series_id = pipeline, series_id
        self._ctx = {"sport": sport, "league": league}

    def game_events(self, closed: bool) -> Iterator[Fetched]:
        """All game events of the series (open or closed), via keyset pagination."""
        cursor, seen = None, set()
        while True:
            query = {"series_id": self.series_id, "closed": str(closed).lower(), "limit": 100}
            if cursor:
                query["after_cursor"] = cursor
            f = self.p.fetch(self.source, "events", f"{GAMMA}/events/keyset", query, {**self._ctx, "closed": closed})
            yield f
            cursor = f.data.get("next_cursor")
            page = tuple(e.get("slug") for e in f.data.get("events", []))
            # stop on the last page, and never loop if the server ignores the cursor
            if not cursor or not page or cursor in seen or page in seen:
                return
            seen.update((cursor, page))

    def price_history(self, market_id: int, token_id: str, start_ts: int, end_ts: int,
                      fidelity_min: int = 60) -> Fetched | None:
        return self.p.fetch(self.source, "price_history", f"{CLOB}/prices-history",
                            {"market": token_id, "startTs": start_ts, "endTs": end_ts, "fidelity": fidelity_min},
                            {**self._ctx, "market_id": market_id, "interval_min": fidelity_min})

    def trades(self, market_id: int, condition_id: str) -> Iterator[Fetched]:
        """Every fill in a market (newest first, cursor-paged). prices-history on thin prop books is the
        midpoint of an empty book, not a price; the tape is the only reliable consensus there."""
        cursor = None
        while True:
            query = {"condition_id": condition_id, "limit": 1000}
            if cursor:
                query["cursor"] = cursor
            f = self.p.fetch(self.source, "trades", f"{DATA}/trades", query,
                             {**self._ctx, "market_id": market_id, "interval_min": TRADE_BUCKET_MIN})
            yield f
            page = f.data.get("pagination") or {}
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor or not f.data.get("data"):
                return
