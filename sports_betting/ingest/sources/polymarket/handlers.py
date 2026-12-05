"""Polymarket NBA moneylines -> snap.exchange_market (one row per team), quotes and hourly prices.
Stored in the same tables/shape as Kalshi so consensus and Kalshi prices are read by the same code."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_betting.common.timeutil import et_date
from sports_betting.db.models import ExchangeCandle, ExchangeQuoteSnapshot, Game, Team
from sports_betting.db.repo import append_if_changed, upsert
from sports_betting.ingest.pipeline import Fetched, handler
from sports_betting.ingest.resolve import entities
from sports_betting.ingest.resolve.ids import league_id, lookup
from sports_betting.ingest.sources.kalshi.handlers import upsert_markets
from sports_betting.ingest.sources.polymarket import parse


@handler("polymarket", "events")
def load_events(s: Session, f: Fetched) -> dict:
    lid = league_id(s, f.ctx["sport"], f.ctx["league"])
    by_name = {n.lower(): i for n, i in s.execute(select(Team.name, Team.id).where(Team.league_id == lid))}
    market_rows, quotes, unmatched, unmatched_players = [], {}, 0, 0
    for ev in f.data.get("events", []):
        codes = parse.slug_codes(ev.get("slug", ""))
        outcomes = parse.moneyline_outcomes(ev)
        if not codes or not outcomes:
            continue
        team_ids = {lookup(s, "team", "kalshi", c) for c in codes}  # Kalshi links are NBA tricodes
        start = outcomes[0]["game_start"]
        game_id = None
        if start and None not in team_ids:
            game_id = entities.find_game(s, lid, et_date(start), team_ids)
            if game_id is None and any(o["result"] for o in outcomes):  # settled but rescheduled
                game_id = entities.find_game_near(s, lid, start, team_ids)
        unmatched += game_id is None
        state = s.scalar(select(Game.state).where(Game.id == game_id)) if game_id else None
        for o in outcomes:
            label = o["outcome"].upper()
            team_id = by_name.get(o["outcome"].lower()) or lookup(
                s, "team", "kalshi", parse.CODE_ALIASES.get(label, label))
            market_rows.append({
                "venue": "polymarket", "ticker": o["ticker"], "event_ticker": o["event_slug"],
                "series_ticker": "nba", "market_kind": "game_winner", "title": o["question"],
                "yes_sub_title": o["outcome"], "strike_type": None, "floor_strike": None, "cap_strike": None,
                "status": "closed" if o["closed"] else "active", "result": o["result"],
                "open_time": None, "close_time": o["game_start"], "rules_primary": None,
                "extra": {"token_id": o["token_id"], "condition_id": o["condition_id"],
                          "outcome_index": o["outcome_index"], "market_slug": o["market_slug"]},
                "first_seen_at": f.fetched_at, "updated_at": f.fetched_at,
                "game_id": game_id, "team_id": team_id, "player_id": None,
            })
            if not o["closed"] and state in (None, "pre") and o["yes_ask"] is not None:
                quotes[o["ticker"]] = {k: o[k] for k in ("yes_bid", "yes_ask", "last_price", "volume")} | {
                    "status": "active", "no_bid": None, "no_ask": None, "yes_bid_size": None,
                    "yes_ask_size": None, "volume_24h": None, "open_interest": o["liquidity"]}
        props, n_unmatched_props = _prop_markets(s, lid, ev, game_id, team_ids, state, f, quotes)
        market_rows += props
        unmatched_players += n_unmatched_props
    ids = upsert_markets(s, market_rows)
    q_rows = [{"market_id": ids[t], **q} for t, q in quotes.items()]
    res = append_if_changed(
        s, ExchangeQuoteSnapshot, q_rows, key=("market_id",),
        compare=("status", "yes_bid", "yes_ask", "last_price", "volume"),
        scope=ExchangeQuoteSnapshot.market_id.in_([r["market_id"] for r in q_rows]),
        observed_at=f.fetched_at, fetch_id=f.fetch_id, tombstones=False)
    return {"markets": len(market_rows), "quotes_inserted": res["inserted"], "unmatched_game_events": unmatched,
            "unmatched_prop_players": unmatched_players}


def _prop_markets(s: Session, lid: int, ev: dict, game_id: int | None, team_ids: set, state: str | None,
                  f: Fetched, quotes: dict) -> tuple[list[dict], int]:
    """Player O/U markets of a game event, linked to the player by name (on either team)."""
    rows, unmatched, cache = [], 0, {}
    for o in parse.prop_rows(ev):
        name = o["player_name"]
        if name not in cache:
            hits = {entities.match_player_by_name(s, lid, name, t) for t in team_ids if t} - {None}
            cache[name] = hits.pop() if len(hits) == 1 else None
        unmatched += cache[name] is None
        rows.append({
            "venue": "polymarket", "ticker": o["ticker"], "event_ticker": ev["slug"], "series_ticker": "nba",
            "market_kind": o["market_kind"], "title": o["question"], "yes_sub_title": name,
            "strike_type": "greater", "floor_strike": o["line"], "cap_strike": None,
            "status": "closed" if o["closed"] else "active", "result": o["result"],
            "open_time": None, "close_time": o["game_start"], "rules_primary": None,
            "extra": {"token_id": o["token_id"], "condition_id": o["condition_id"], "outcome_index": 0,
                      "settlement_value": str(o["settlement_value"]) if o["settlement_value"] is not None else None,
                      "volume": str(o["volume"]) if o["volume"] is not None else None},
            "first_seen_at": f.fetched_at, "updated_at": f.fetched_at,
            "game_id": game_id, "team_id": None, "player_id": cache[name],
        })
        if not o["closed"] and state in (None, "pre") and o["yes_ask"] is not None:
            quotes[o["ticker"]] = {k: o[k] for k in ("yes_bid", "yes_ask", "last_price", "volume")} | {
                "status": "active", "no_bid": None, "no_ask": None, "yes_bid_size": None,
                "yes_ask_size": None, "volume_24h": None, "open_interest": o["liquidity"]}
    return rows, unmatched


@handler("polymarket", "price_history")
def load_price_history(s: Session, f: Fetched) -> dict:
    mid, interval = f.ctx["market_id"], f.ctx["interval_min"]
    rows = {r["period_end"]: {"market_id": mid, "interval_min": interval, "period_end": r["period_end"],
                              "price_close": r["price"], "fetch_id": f.fetch_id}
            for r in parse.history_rows(f.data)}
    upsert(s, ExchangeCandle, list(rows.values()), ["market_id", "interval_min", "period_end"],
           ["price_close", "fetch_id"])
    return {"candles": len(rows)}


@handler("polymarket", "trades")
def load_trades(s: Session, f: Fetched) -> dict:
    """One page of fills -> 5-minute candles (YES-equivalent open/high/low/close, VWAP as price_mean, share
    volume). A bucket split across two pages (markets with >1000 fills) keeps the later-processed page's
    fills only; that bucket is the page's oldest, far from the pre-tip window that matters."""
    mid, interval = f.ctx["market_id"], f.ctx["interval_min"]
    buckets: dict = {}
    for t in sorted(parse.trade_rows(f.data), key=lambda t: t["at"]):
        secs = interval * 60
        end = datetime.fromtimestamp((int(t["at"].timestamp()) // secs + 1) * secs, UTC)
        buckets.setdefault(end, []).append(t)
    rows = []
    for end, ts in buckets.items():
        px = [t["yes_price"] for t in ts]
        vol = sum(t["size"] for t in ts)
        vwap = sum(t["yes_price"] * t["size"] for t in ts) / vol if vol > 0 else px[-1]
        rows.append({"market_id": mid, "interval_min": interval, "period_end": end,
                     "price_open": dec4(px[0]), "price_high": dec4(max(px)), "price_low": dec4(min(px)),
                     "price_close": dec4(px[-1]), "price_mean": dec4(vwap), "volume": round(vol, 2),
                     "fetch_id": f.fetch_id})
    upsert(s, ExchangeCandle, rows, ["market_id", "interval_min", "period_end"],
           ["price_open", "price_high", "price_low", "price_close", "price_mean", "volume", "fetch_id"])
    return {"trades": sum(len(v) for v in buckets.values()), "trade_candles": len(rows)}


def dec4(x: float) -> Decimal:
    return Decimal(str(round(min(max(x, 0.0), 1.0), 4)))
