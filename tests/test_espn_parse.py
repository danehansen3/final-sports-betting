from decimal import Decimal

from sports_betting.ingest.sources.espn import parse
from tests.conftest import load_fixture


def implied(american: int) -> float:
    return 100 / (american + 100) if american > 0 else -american / (-american + 100)


def test_american_and_line():
    assert parse.american("+155") == 155
    assert parse.american("-110") == -110
    assert parse.american("EVEN") == 100
    assert parse.american("OFF") is None
    assert parse.american(-108.0) == -108
    assert parse.line("+4.5") == Decimal("4.5")
    assert parse.line("PK") == 0
    assert parse.line("") is None


def test_scoreboard():
    games = parse.parse_scoreboard(load_fixture("espn_scoreboard_20261205.json"))
    g = next(g for g in games if g["event_id"] == "401909452")
    assert (g["home_team_espn_id"], g["away_team_espn_id"]) == ("8", "2")
    assert g["season_year"] == 2027 and g["season_type"] == 2
    assert g["state"] == "pre" and g["home_score"] is None
    assert g["venue"]["name"] == "Little Caesars Arena"


def test_odds_with_phases():
    rows = parse.parse_odds(load_fixture("espn_odds_401909452.json"))
    by = {(r["phase"], r["market"], r["selection"]): r for r in rows}
    assert by[("current", "ml", "home")]["price_american"] is not None
    assert by[("open", "total", "over")]["line"] is not None
    # spreads are from each side's perspective
    assert by[("current", "spread", "home")]["line"] == -by[("current", "spread", "away")]["line"]


def test_historic_odds_have_close():
    rows = parse.parse_odds(load_fixture("espn_odds_401809238_historic.json"))
    by = {(r["phase"], r["market"], r["selection"]): r for r in rows}
    assert by[("close", "ml", "home")]["price_american"] == -180
    assert by[("open", "ml", "home")]["price_american"] == -198
    assert by[("close", "total", "over")]["line"] == Decimal("241.5")


def test_props_over_listed_first():
    """For two-way player totals, the first item is the Over. Check against the milestone ladder:
    P(Over X.5) should be close to P(X+1 or more) from the same book's milestone market."""
    rows = parse.parse_prop_bets(load_fixture("espn_props_401909452.json"))
    milestones = {(r["subject_key"], r["line"]): r["price_american"]
                  for r in rows if r["prop_type"] == "Points Milestones"}
    pairs = {}
    for r in rows:
        if r["prop_type"] == "Total Points" and r["subject_key"].startswith("athlete:"):
            pairs.setdefault((r["subject_key"], r["line"]), {})[r["side"]] = r["price_american"]
    checked = agree = 0
    for (subject, ln), sides in pairs.items():
        ms = milestones.get((subject, ln + Decimal("0.5")))
        if ms is None or set(sides) != {"over", "under"}:
            continue
        checked += 1
        p_ms = implied(ms)
        agree += abs(implied(sides["over"]) - p_ms) < abs(implied(sides["under"]) - p_ms)
    assert checked >= 5
    assert agree / checked >= 0.9


def test_props_sides_and_subjects():
    rows = parse.parse_prop_bets(load_fixture("espn_props_401909452.json"))
    assert len(rows) == 881
    assert {r["side"] for r in rows if r["prop_type"] == "Points Milestones"} == {"yes"}
    assert all(r["line"] is not None for r in rows if r["prop_type"].startswith("Total "))


def test_injuries():
    rows = parse.parse_injuries(load_fixture("espn_injuries.json"))
    assert rows and all(r["espn_athlete_id"].isdigit() for r in rows)
    assert {"status", "return_date", "espn_team_id"} <= set(rows[0])
