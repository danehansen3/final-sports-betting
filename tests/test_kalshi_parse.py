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
