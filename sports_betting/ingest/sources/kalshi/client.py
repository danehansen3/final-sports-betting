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

    def settled_markets(self, series_ticker: str, market_kind: str, historical: bool) -> Iterator[Fetched]:
        """Settled markets of a series. Kalshi moves older markets to /historical/markets."""
        url = f"{self.base}/historical/markets" if historical else f"{self.base}/markets"
        cursor = None
        while True:
            query = {"series_ticker": series_ticker, "limit": 1000}
            if not historical:
                query["status"] = "settled"
            if cursor:
                query["cursor"] = cursor
            f = self.p.fetch(self.source, "markets_history", url, query,
                             {**self._ctx, "series_ticker": series_ticker, "market_kind": market_kind,
                              "historical": historical})
            yield f
            cursor = f.data.get("cursor")
            if not cursor or not f.data.get("markets"):
                return

    def candles(self, market_id: int, ticker: str, series_ticker: str, historical: bool,
                start_ts: int, end_ts: int, interval_min: int = 60) -> Fetched | None:
        path = (f"historical/markets/{ticker}/candlesticks" if historical
                else f"series/{series_ticker}/markets/{ticker}/candlesticks")
        return self.p.fetch(self.source, "candles", f"{self.base}/{path}",
                            {"start_ts": start_ts, "end_ts": end_ts, "period_interval": interval_min},
                            {**self._ctx, "market_id": market_id, "ticker": ticker, "interval_min": interval_min},
                            ok_statuses=frozenset({200, 404}))

    def trades(self, market_id: int, ticker: str, historical: bool, min_ts: int, max_ts: int) -> Iterator[Fetched]:
        """The fill tape for one market in [min_ts, max_ts], cursor-paged (archived markets live under
        /historical/trades)."""
        path = "historical/trades" if historical else "markets/trades"
        cursor = None
        while True:
            query = {"ticker": ticker, "min_ts": min_ts, "max_ts": max_ts, "limit": 1000}
            if cursor:
                query["cursor"] = cursor
            f = self.p.fetch(self.source, "trades", f"{self.base}/{path}", query,
                             {**self._ctx, "market_id": market_id, "ticker": ticker})
            yield f
            cursor = f.data.get("cursor")
            if not cursor or not f.data.get("trades"):
                return

    def event_candles(self, event_ticker: str, series_ticker: str, start_ts: int, end_ts: int,
                      interval_min: int = 60) -> Iterator[Fetched]:
        """Candles for every market of a (live, not yet archived) event in one request. Kalshi caps the
        candles per response and reports the last period it covered as adjusted_end_ts; we page from there."""
        while start_ts < end_ts:
            f = self.p.fetch(self.source, "event_candles",
                             f"{self.base}/series/{series_ticker}/events/{event_ticker}/candlesticks",
                             {"start_ts": start_ts, "end_ts": end_ts, "period_interval": interval_min},
                             {**self._ctx, "event_ticker": event_ticker, "interval_min": interval_min},
                             ok_statuses=frozenset({200, 404}))
            if f is None:  # 404: no such event
                return
            yield f
            covered = f.data.get("adjusted_end_ts")
            if not covered or covered >= end_ts or covered <= start_ts:
                return
            start_ts = covered
