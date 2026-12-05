"""Kalshi public market data (no auth). Trading endpoints come later, in the execution module."""

from collections.abc import Iterator

from sports_betting.ingest.pipeline import Fetched, Pipeline


class KalshiClient:
    source = "kalshi"

    def __init__(self, pipeline: Pipeline, base_url: str, sport: str, league: str):
        self.p, self.base = pipeline, base_url.rstrip("/")
        self._ctx = {"sport": sport, "league": league}

    def events(self, series_ticker: str, market_kind: str, status: str = "open") -> Iterator[Fetched]:
        """All events (with nested markets) of a series, one Fetched per page."""
        cursor = None
        while True:
            query = {"series_ticker": series_ticker, "status": status, "with_nested_markets": "true", "limit": 200}
            if cursor:
                query["cursor"] = cursor
            f = self.p.fetch(self.source, "events", f"{self.base}/events", query,
                             {**self._ctx, "series_ticker": series_ticker, "market_kind": market_kind})
            yield f
            cursor = f.data.get("cursor")
            if not cursor or not f.data.get("events"):
                return

    def markets(self, tickers: list[str]) -> Fetched:
        return self.p.fetch(self.source, "markets", f"{self.base}/markets",
                            {"tickers": ",".join(tickers), "limit": len(tickers)}, self._ctx)
