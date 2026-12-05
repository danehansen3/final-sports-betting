"""Pure parsers for Polymarket's public Gamma (catalog) and CLOB (price history) APIs."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sports_betting.common.timeutil import parse_iso

# Polymarket slug codes / outcome labels that differ from the NBA tricode.
CODE_ALIASES = {"PHO": "PHX"}


def dec(v: Any) -> Decimal | None:
    if v in (None, ""):
        return None
    return Decimal(str(v))


def _game_start(m: dict) -> datetime | None:
    """'2026-12-06 00:30:00+00' -> aware datetime."""
    v = m.get("gameStartTime")
    return parse_iso(v.replace(" ", "T").replace("+00", "+00:00")) if v else None


def slug_codes(event_slug: str) -> tuple[str, str] | None:
    """'nba-bos-det-2026-12-05' -> ('BOS', 'DET') as (away, home) tricodes."""
    parts = event_slug.split("-")
    if len(parts) != 6 or parts[0] != "nba":
        return None
    return tuple(CODE_ALIASES.get(p.upper(), p.upper()) for p in parts[1:3])  # type: ignore[return-value]


def moneyline_outcomes(event: dict) -> list[dict]:
    """One row per (moneyline market, outcome) — i.e. per team — mirroring Kalshi's per-team markets.
    Gamma's bestBid/bestAsk are for outcome 0; outcome 1's book is the complement."""
    out = []
    for m in event.get("markets", []):
        if m.get("sportsMarketType") != "moneyline":
            continue
        outcomes = json.loads(m.get("outcomes") or "[]")
        tokens = json.loads(m.get("clobTokenIds") or "[]")
        prices = json.loads(m.get("outcomePrices") or "[]")
        if len(outcomes) != 2 or len(tokens) != 2:
            continue
        bid0, ask0 = dec(m.get("bestBid")), dec(m.get("bestAsk"))
        closed = bool(m.get("closed"))
        for i in (0, 1):
            bid = bid0 if i == 0 else (1 - ask0 if ask0 is not None else None)
            ask = ask0 if i == 0 else (1 - bid0 if bid0 is not None else None)
            result = None
            if closed and len(prices) == 2 and {str(p) for p in prices} <= {"0", "1"}:
                result = "yes" if str(prices[i]) == "1" else "no"
            out.append({
                "event_slug": event["slug"],
                "market_slug": m["slug"],
                "ticker": f"{m['slug']}#{i}",
                "outcome": outcomes[i],
                "outcome_index": i,
                "token_id": tokens[i],
                "condition_id": m.get("conditionId"),
                "game_start": _game_start(m),
                "closed": closed,
                "result": result,
                "yes_bid": bid,
                "yes_ask": ask,
                "last_price": dec(m.get("lastTradePrice")) if i == 0 else (
                    1 - dec(m["lastTradePrice"]) if m.get("lastTradePrice") is not None else None),
                "volume": dec(m.get("volumeNum")),
                "liquidity": dec(m.get("liquidityNum")),
                "question": m.get("question"),
            })
    return out


PROP_KINDS = {"points": "player_pts", "rebounds": "player_reb", "assists": "player_ast", "threes": "player_3pm"}


def prop_rows(event: dict) -> list[dict]:
    """Player O/U markets ("Jayson Tatum: Points O/U 25.5"), one row per market priced on the Yes (over)
    token, shaped like Kalshi's "k+" rungs: Yes iff stat > line, i.e. floor_strike = line, 'greater'.
    Settlement value is the Yes token's final price (1/0, or 0.5-ish when voided)."""
    out = []
    for m in event.get("markets", []):
        kind = PROP_KINDS.get(m.get("sportsMarketType"))
        q = m.get("question") or ""
        tokens = json.loads(m.get("clobTokenIds") or "[]")
        if not kind or ":" not in q or m.get("line") is None or len(tokens) != 2:
            continue
        prices = json.loads(m.get("outcomePrices") or "[]")
        closed = bool(m.get("closed"))
        settle = dec(prices[0]) if closed and prices else None
        result = None
        if settle is not None:
            result = "yes" if settle == 1 else "no" if settle == 0 else "void"
        out.append({
            "ticker": m["slug"], "market_kind": kind, "player_name": q.split(":", 1)[0].strip(),
            "line": dec(m["line"]), "token_id": tokens[0], "condition_id": m.get("conditionId"),
            "game_start": _game_start(m), "closed": closed, "result": result, "settlement_value": settle,
            "yes_bid": dec(m.get("bestBid")), "yes_ask": dec(m.get("bestAsk")),
            "last_price": dec(m.get("lastTradePrice")), "volume": dec(m.get("volumeNum")),
            "liquidity": dec(m.get("liquidityNum")), "question": q,
        })
    return out


def history_rows(data: dict) -> list[dict]:
    """prices-history -> [{period_end, price}] (Polymarket's 'p' is the outcome token's price)."""
    return [{"period_end": datetime.fromtimestamp(pt["t"], UTC), "price": dec(pt["p"])}
            for pt in data.get("history", [])]


def trade_rows(data: dict) -> list[dict]:
    """data-api v2 /trades -> [{at, yes_price, size}]: each fill expressed as the YES token's price
    (a No fill at q is a Yes fill at 1 - q)."""
    out = []
    for t in data.get("data", []):
        price, idx = t.get("price"), t.get("outcome_index")
        if price is None or idx not in (0, 1):
            continue
        yes = float(price) if idx == 0 else 1.0 - float(price)
        out.append({"at": datetime.fromtimestamp(int(t["timestamp"]), UTC), "yes_price": yes,
                    "size": float(t.get("size") or 0.0)})
    return out
