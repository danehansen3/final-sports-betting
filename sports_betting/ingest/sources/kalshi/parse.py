"""Pure parsers for Kalshi's public market-data API (trade-api/v2)."""

import re
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from sports_betting.common.timeutil import parse_iso

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
_EVENT_RE = re.compile(r"^(?P<series>[A-Z0-9]+)-(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})(?P<teams>[A-Z]+)$")


def dec(v: Any) -> Decimal | None:
    if v in (None, ""):
        return None
    try:
        return Decimal(str(v))
    except InvalidOperation:
        return None


def parse_event_ticker(event_ticker: str) -> tuple[date, str] | None:
    """'KXNBAGAME-26DEC04SASDAL' -> (date(2026, 12, 4), 'SASDAL'). The date is the US (ET) game date."""
    m = _EVENT_RE.match(event_ticker)
    if not m or m["mon"] not in _MONTHS:
        return None
    return date(2000 + int(m["yy"]), _MONTHS[m["mon"]], int(m["dd"])), m["teams"]


def split_team_codes(teams: str, known: set[str]) -> tuple[str, str] | None:
    """'SASDAL' -> ('SAS', 'DAL') using the set of known codes (handles 2-4 letter codes)."""
    for i in range(2, len(teams) - 1):
        a, b = teams[:i], teams[i:]
        if a in known and b in known:
            return a, b
    return None


def player_name(yes_sub_title: str | None) -> str | None:
    """'Cooper Flagg: 15+' -> 'Cooper Flagg'."""
    if not yes_sub_title or ":" not in yes_sub_title:
        return None
    return yes_sub_title.split(":", 1)[0].strip()


def market_row(m: dict, series_ticker: str, market_kind: str, seen_at: datetime) -> dict:
    custom = m.get("custom_strike") or {}
    return {
        "venue": "kalshi",
        "ticker": m["ticker"],
        "event_ticker": m["event_ticker"],
        "series_ticker": series_ticker,
        "market_kind": market_kind,
        "title": m.get("title"),
        "yes_sub_title": m.get("yes_sub_title"),
        "strike_type": m.get("strike_type"),
        "floor_strike": dec(m.get("floor_strike")),
        "cap_strike": dec(m.get("cap_strike")),
        "status": m.get("status"),
        "result": m.get("result") or None,
        "open_time": parse_iso(m.get("open_time")),
        "close_time": parse_iso(m.get("close_time")),
        "rules_primary": m.get("rules_primary"),
        "extra": {
            "custom_strike": custom,
            "occurrence_datetime": m.get("occurrence_datetime"),
            "expected_expiration_time": m.get("expected_expiration_time"),
            "no_sub_title": m.get("no_sub_title"),
            "settlement_value": m.get("settlement_value_dollars"),
            "settlement_ts": m.get("settlement_ts"),
            "expiration_value": m.get("expiration_value") or None,
        },
        "first_seen_at": seen_at,
        "updated_at": seen_at,
    }


def quote_row(m: dict) -> dict:
    return {
        "status": m.get("status"),
        "yes_bid": dec(m.get("yes_bid_dollars")),
        "yes_ask": dec(m.get("yes_ask_dollars")),
        "no_bid": dec(m.get("no_bid_dollars")),
        "no_ask": dec(m.get("no_ask_dollars")),
        "yes_bid_size": dec(m.get("yes_bid_size_fp")),
        "yes_ask_size": dec(m.get("yes_ask_size_fp")),
        "last_price": dec(m.get("last_price_dollars")),
        "volume": dec(m.get("volume_fp")),
        "volume_24h": dec(m.get("volume_24h_fp")),
        "open_interest": dec(m.get("open_interest_fp")),
    }


def _field(d: dict, name: str, suffix: str) -> Decimal | None:
    """The live API names fields 'close_dollars' / 'volume_fp'; /historical uses 'close' / 'volume'."""
    v = d.get(f"{name}_{suffix}")
    return dec(v if v is not None else d.get(name))


def candle_row(c: dict) -> dict:
    price, bid, ask = c.get("price") or {}, c.get("yes_bid") or {}, c.get("yes_ask") or {}
    return {
        "period_end": datetime.fromtimestamp(c["end_period_ts"], UTC),
        "price_open": _field(price, "open", "dollars"),
        "price_high": _field(price, "high", "dollars"),
        "price_low": _field(price, "low", "dollars"),
        "price_close": _field(price, "close", "dollars"),
        "price_mean": _field(price, "mean", "dollars"),
        "yes_bid_close": _field(bid, "close", "dollars"),
        "yes_ask_close": _field(ask, "close", "dollars"),
        "volume": _field(c, "volume", "fp"),
        "open_interest": _field(c, "open_interest", "fp"),
    }


def trade_rows(data: dict) -> list[dict]:
    """/markets/trades or /historical/trades -> rows for snap.exchange_trade (YES price; the taker's side)."""
    out = []
    for t in data.get("trades", []):
        price = _field(t, "yes_price", "dollars")
        side = t.get("taker_side")
        if price is None or side not in ("yes", "no") or not t.get("trade_id"):
            continue
        out.append({"trade_id": t["trade_id"], "traded_at": parse_iso(t["created_time"]), "yes_price": price,
                    "count": _field(t, "count", "fp") or 0, "taker_side": side})
    return out
