from datetime import date
from decimal import Decimal

from sports_betting.ingest.sources.kalshi import parse
from tests.conftest import load_fixture

CODES = {"SAS", "DAL", "BOS", "DET", "NYK", "GSW"}


def test_event_ticker():
    assert parse.parse_event_ticker("KXNBAGAME-26DEC04SASDAL") == (date(2026, 12, 4), "SASDAL")
    assert parse.parse_event_ticker("KXNBAPTS-26DEC05BOSDET") == (date(2026, 12, 5), "BOSDET")
    assert parse.parse_event_ticker("KXNBAMVP-27") is None


def test_split_codes():
    assert parse.split_team_codes("SASDAL", CODES) == ("SAS", "DAL")
    assert parse.split_team_codes("XXXDAL", CODES) is None


def test_player_name():
    assert parse.player_name("Cooper Flagg: 15+") == "Cooper Flagg"
    assert parse.player_name("Dallas") is None


def test_quote_row():
    m = load_fixture("kalshi_events_KXNBAGAME.json")["events"][0]["markets"][0]
    q = parse.quote_row(m)
    assert isinstance(q["yes_ask"], Decimal) and Decimal(0) <= q["yes_ask"] <= Decimal(1)


def test_candle_row_reads_live_and_historical_field_names():
    live = {"end_period_ts": 1796446800, "volume_fp": "80.74", "open_interest_fp": "80.74",
            "price": {"close_dollars": "0.0400", "mean_dollars": "0.1745"},
            "yes_bid": {"close_dollars": "0.0300"}, "yes_ask": {"close_dollars": "0.1200"}}
    hist = {"end_period_ts": 1781240400, "volume": "137.36", "open_interest": "6830.60",
            "price": {"close": "0.0900"}, "yes_bid": {"close": "0.0800"}, "yes_ask": {"close": "0.0900"}}
    a, b = parse.candle_row(live), parse.candle_row(hist)
    assert (a["yes_bid_close"], a["yes_ask_close"], a["price_close"], a["volume"]) == (
        Decimal("0.0300"), Decimal("0.1200"), Decimal("0.0400"), Decimal("80.74"))
    assert (b["yes_bid_close"], b["yes_ask_close"], b["open_interest"]) == (
        Decimal("0.0800"), Decimal("0.0900"), Decimal("6830.60"))


def test_trade_rows_read_live_and_historical_formats():
    data = {"trades": [
        {"trade_id": "a", "created_time": "2026-11-29T20:29:16.86Z", "yes_price_dollars": "0.4700",
         "count_fp": "12.50", "taker_side": "no"},
        {"trade_id": "b", "created_time": "2026-03-01T07:33:15Z", "yes_price": "0.41", "count": 3,
         "taker_side": "yes"},
        {"trade_id": "c", "created_time": "2026-03-01T07:33:15Z", "yes_price": "0.41", "count": 3}]}  # no side: skipped
    rows = parse.trade_rows(data)
    assert [r["trade_id"] for r in rows] == ["a", "b"]
    assert rows[0]["yes_price"] == Decimal("0.47") and rows[0]["count"] == Decimal("12.50")
    assert rows[0]["taker_side"] == "no" and rows[1]["yes_price"] == Decimal("0.41")
