from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from sports_betting.db.models import (
    ExchangeCandle,
    ExchangeMarket,
    ExchangeQuoteSnapshot,
    ExchangeTrade,
    ExternalId,
    Game,
)
from sports_betting.db.repo import MAX_PARAMS, append_if_changed, upsert
from sports_betting.ingest.pipeline import Fetched, handler
from sports_betting.ingest.resolve import entities
from sports_betting.ingest.resolve.ids import league_id, link, lookup
from sports_betting.ingest.sources.kalshi import parse

# Columns refreshed on every sighting; ids are only filled in, never cleared.
_MUTABLE = ("title", "yes_sub_title", "status", "result", "close_time", "rules_primary", "extra", "updated_at")
_LINKS = ("game_id", "team_id", "player_id")


def upsert_markets(s: Session, rows: list[dict]) -> dict[str, int]:
    """Insert/refresh markets; batched under Postgres's 65,535 bind-parameter limit (a Polymarket events
    page with props holds tens of thousands of markets). Duplicate tickers in one call: last one wins."""
    if not rows:
        return {}
    rows = list({r["ticker"]: r for r in rows}.values())
    batch = max(1, MAX_PARAMS // len(rows[0]))
    for i in range(0, len(rows), batch):
        stmt = pg_insert(ExchangeMarket).values(rows[i:i + batch])
        set_ = {c: stmt.excluded[c] for c in _MUTABLE}
        set_.update({c: func.coalesce(stmt.excluded[c], getattr(ExchangeMarket, c)) for c in _LINKS if c in rows[0]})
        s.execute(stmt.on_conflict_do_update(index_elements=["venue", "ticker"], set_=set_))
    ids: dict[str, int] = {}
    tickers = [r["ticker"] for r in rows]
    for i in range(0, len(tickers), 20_000):
        ids.update(s.execute(select(ExchangeMarket.ticker, ExchangeMarket.id).where(
            ExchangeMarket.venue == rows[0]["venue"], ExchangeMarket.ticker.in_(tickers[i:i + 20_000]))).all())
    return ids


def _kalshi_codes(s: Session) -> set[str]:
    return set(s.scalars(select(ExternalId.external_key).where(
        ExternalId.entity_type == "team", ExternalId.source == "kalshi")))


def _resolve_game(s: Session, lid: int, event_ticker: str, codes: set[str]) -> int | None:
    parsed = parse.parse_event_ticker(event_ticker)
    if not parsed:
        return None
    day, teams = parsed
    pair = parse.split_team_codes(teams, codes)
    if not pair:
        return None
    team_ids = {lookup(s, "team", "kalshi", c) for c in pair}
    return entities.find_game(s, lid, day, team_ids) if None not in team_ids else None


def _resolve_team(s: Session, m: dict, kind: str) -> int | None:
    custom = m.get("custom_strike") or {}
    uuid = custom.get("basketball_team")
    if kind == "game_winner":
        team_id = lookup(s, "team", "kalshi", m["ticker"].rsplit("-", 1)[1])
        if team_id and uuid:
            link(s, "team", "kalshi_uuid", uuid, team_id)  # teaches prop markets which team a player is on
        return team_id
    return lookup(s, "team", "kalshi_uuid", uuid) if uuid else None


def _resolve_player(s: Session, lid: int, m: dict, team_id: int | None) -> int | None:
    uuid = (m.get("custom_strike") or {}).get("basketball_player")
    if not uuid:
        return None
    pid = lookup(s, "player", "kalshi_uuid", uuid)
    if pid is None and (name := parse.player_name(m.get("yes_sub_title"))):
        pid = entities.match_player_by_name(s, lid, name, team_id)
        if pid is not None:
            link(s, "player", "kalshi_uuid", uuid, pid)
    return pid


@handler("kalshi", "events")
def load_events(s: Session, f: Fetched) -> dict:
    lid = league_id(s, f.ctx["sport"], f.ctx["league"])
    series, kind = f.ctx["series_ticker"], f.ctx["market_kind"]
    codes = _kalshi_codes(s)
    market_rows: list[dict] = []
    quotes: dict[str, dict] = {}
    n_unmatched_game = n_unmatched_player = 0
    for ev in f.data.get("events", []):
        game_id = _resolve_game(s, lid, ev["event_ticker"], codes)
        n_unmatched_game += game_id is None
        game_state = s.scalar(select(Game.state).where(Game.id == game_id)) if game_id else None
        for m in ev.get("markets", []):
            row = parse.market_row(m, series, kind, f.fetched_at)
            row["game_id"] = game_id
            row["team_id"] = _resolve_team(s, m, kind)
            row["player_id"] = _resolve_player(s, lid, m, row["team_id"]) if kind.startswith("player_") else None
            n_unmatched_player += kind.startswith("player_") and row["player_id"] is None
            market_rows.append(row)
            # Pre-game quotes only; in-play prices are out of scope for now.
            if game_state in (None, "pre") and m.get("status") == "active":
                quotes[m["ticker"]] = parse.quote_row(m)
    ids = upsert_markets(s, market_rows)
    q_rows = [{"market_id": ids[t], **q} for t, q in quotes.items()]
    result = append_if_changed(
        s, ExchangeQuoteSnapshot, q_rows,
        key=("market_id",),
        compare=("status", "yes_bid", "yes_ask", "no_bid", "no_ask", "yes_bid_size", "yes_ask_size",
                 "last_price", "volume", "open_interest"),
        scope=ExchangeQuoteSnapshot.market_id.in_([r["market_id"] for r in q_rows]),
        observed_at=f.fetched_at, fetch_id=f.fetch_id, tombstones=False,
    )
    return {"markets": len(market_rows), "quotes_inserted": result["inserted"],
            "unmatched_game_events": n_unmatched_game, "unmatched_player_markets": n_unmatched_player}


@handler("kalshi", "markets")
def load_markets(s: Session, f: Fetched) -> dict:
    """Status/result refresh for markets we already track (used for settlement)."""
    known = dict(s.execute(select(ExchangeMarket.ticker, ExchangeMarket.series_ticker).where(
        ExchangeMarket.venue == "kalshi",
        ExchangeMarket.ticker.in_([m["ticker"] for m in f.data.get("markets", [])]))).all())
    rows = []
    for m in f.data.get("markets", []):
        if m["ticker"] not in known:
            continue
        row = parse.market_row(m, known[m["ticker"]], "", f.fetched_at)
        rows.append({k: row[k] for k in ("venue", "ticker", "event_ticker", "series_ticker", "market_kind",
                                          "first_seen_at", *_MUTABLE)})
    upsert_markets(s, rows)
    return {"markets_refreshed": len(rows), "settled": sum(1 for r in rows if r["result"])}


def unsettled_tickers(s: Session, now: datetime) -> list[str]:
    """Tracked markets without a result whose game is over (or whose close time passed)."""
    return list(s.scalars(
        select(ExchangeMarket.ticker)
        .outerjoin(Game, Game.id == ExchangeMarket.game_id)
        .where(ExchangeMarket.venue == "kalshi", ExchangeMarket.result.is_(None))
        .where((Game.state == "post") | (ExchangeMarket.close_time < now))
    ))


@handler("kalshi", "markets_history")
def load_markets_history(s: Session, f: Fetched) -> dict:
    """Settled markets (from /historical/markets or /markets?status=settled), linked to games."""
    lid = league_id(s, f.ctx["sport"], f.ctx["league"])
    series, kind = f.ctx["series_ticker"], f.ctx["market_kind"]
    codes = _kalshi_codes(s)
    games: dict[str, int | None] = {}
    rows = []
    for m in f.data.get("markets", []):
        ev = m["event_ticker"]
        if ev not in games:
            games[ev] = _resolve_game(s, lid, ev, codes)
        row = parse.market_row(m, series, kind, f.fetched_at)
        row["extra"]["historical"] = bool(f.ctx.get("historical"))
        row["game_id"] = games[ev]
        row["team_id"] = _resolve_team(s, m, kind)
        row["player_id"] = _resolve_player(s, lid, m, row["team_id"]) if kind.startswith("player_") else None
        rows.append(row)
    upsert_markets(s, rows)
    return {"markets": len(rows), "unmatched_game_events": sum(g is None for g in games.values())}


def _upsert_candles(s: Session, market_id: int, interval: int, candles: list[dict], fetch_id: int) -> int:
    rows = {}
    for c in candles or []:
        r = parse.candle_row(c)
        rows[r["period_end"]] = {"market_id": market_id, "interval_min": interval, "fetch_id": fetch_id, **r}
    upsert(s, ExchangeCandle, list(rows.values()), ["market_id", "interval_min", "period_end"],
           [c for c in next(iter(rows.values()), {}) if c not in ("market_id", "interval_min", "period_end")])
    return len(rows)


@handler("kalshi", "candles")
def load_candles(s: Session, f: Fetched) -> dict:
    return {"candles": _upsert_candles(s, f.ctx["market_id"], f.ctx["interval_min"],
                                       f.data.get("candlesticks"), f.fetch_id)}


@handler("kalshi", "event_candles")
def load_event_candles(s: Session, f: Fetched) -> dict:
    """All markets of one event; market_tickers[i] goes with market_candlesticks[i]."""
    tickers = f.data.get("market_tickers") or []
    ids = dict(s.execute(select(ExchangeMarket.ticker, ExchangeMarket.id).where(
        ExchangeMarket.venue == "kalshi", ExchangeMarket.ticker.in_(tickers))).all())
    n = 0
    for ticker, candles in zip(tickers, f.data.get("market_candlesticks") or [], strict=True):
        if ticker in ids:
            n += _upsert_candles(s, ids[ticker], f.ctx["interval_min"], candles, f.fetch_id)
    return {"candles": n, "unknown_markets": sum(t not in ids for t in tickers)}


@handler("kalshi", "trades")
def load_trades(s: Session, f: Fetched) -> dict:
    rows = [{**r, "market_id": f.ctx["market_id"], "fetch_id": f.fetch_id} for r in parse.trade_rows(f.data)]
    rows = list({r["trade_id"]: r for r in rows}.values())
    for i in range(0, len(rows), 5000):
        upsert(s, ExchangeTrade, rows[i:i + 5000], ["trade_id"], ["yes_price", "count", "taker_side", "fetch_id"])
    return {"trades": len(rows)}
