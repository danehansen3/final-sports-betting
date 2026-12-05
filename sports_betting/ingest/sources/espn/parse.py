"""Pure parsers for ESPN's public JSON endpoints. No DB access; each returns plain dicts."""

import re
from collections import OrderedDict
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from sports_betting.common.timeutil import parse_iso

# ESPN "provider"/"casino" ids -> our book names (verified ids only). Others fall back to the
# provider name, or espn_casino_<id> when only a $ref is given.
BOOKS = {"100": "DraftKings"}


def ref_id(ref: str | None, kind: str) -> str | None:
    """'http://.../seasons/2027/athletes/4251?lang=en' -> '4251' for kind='athletes'."""
    if not ref:
        return None
    m = re.search(rf"/{kind}/(\d+)", ref)
    return m.group(1) if m else None


def american(value: Any) -> int | None:
    if value is None:
        return None
    s = str(value).strip().upper()
    if s in ("EVEN", "EV"):
        return 100
    try:
        n = int(Decimal(s.replace("+", "")))
    except InvalidOperation:
        return None  # "OFF", "", "-" ...
    return n if abs(n) >= 100 else None


def line(value: Any) -> Decimal | None:
    if value is None:
        return None
    s = str(value).strip().upper()
    if s in ("PK", "PICK", "EVEN"):
        return Decimal(0)
    try:
        return Decimal(s.replace("+", ""))
    except InvalidOperation:
        return None


def book_name(provider: dict) -> str:
    pid = str(provider.get("id") or ref_id(provider.get("$ref"), "casinos") or "")
    return BOOKS.get(pid) or provider.get("name") or f"espn_casino_{pid}"


def _int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# --- site API --------------------------------------------------------------------------------------


def parse_scoreboard(data: dict) -> list[dict]:
    games = []
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        if set(teams) != {"home", "away"}:
            continue
        st = comp["status"]["type"]
        venue = comp.get("venue") or {}
        addr = venue.get("address") or {}
        state = st.get("state")
        games.append(
            {
                "event_id": ev["id"],
                "season_year": ev["season"]["year"],
                "season_type": ev["season"]["type"],
                "season_label": ev["season"].get("slug"),
                "scheduled_at": parse_iso(comp.get("date") or ev["date"]),
                "neutral_site": bool(comp.get("neutralSite")),
                "venue": {
                    "espn_id": venue.get("id"),
                    "name": venue.get("fullName"),
                    "city": addr.get("city"),
                    "state": addr.get("state"),
                    "country": addr.get("country"),
                    "indoor": venue.get("indoor"),
                }
                if venue.get("id")
                else None,
                "home_team_espn_id": teams["home"]["team"]["id"],
                "away_team_espn_id": teams["away"]["team"]["id"],
                "state": state,
                "status_name": st.get("name"),
                "status_detail": st.get("detail"),
                "period": comp["status"].get("period"),
                "home_score": _int(teams["home"].get("score")) if state != "pre" else None,
                "away_score": _int(teams["away"].get("score")) if state != "pre" else None,
            }
        )
    return games


def parse_roster(data: dict) -> list[dict]:
    out = []
    for a in data.get("athletes", []):
        dob = parse_iso(a.get("dateOfBirth"))
        out.append(
            {
                "espn_id": a["id"],
                "full_name": a.get("fullName") or a.get("displayName"),
                "first_name": a.get("firstName"),
                "last_name": a.get("lastName"),
                "position": (a.get("position") or {}).get("abbreviation"),
                "birth_date": dob.date() if dob else None,
                "height_in": a.get("height"),
                "weight_lb": a.get("weight"),
            }
        )
    return out


def parse_injuries(data: dict) -> list[dict]:
    out = []
    for team in data.get("injuries", []):
        for inj in team.get("injuries", []):
            a = inj.get("athlete") or {}
            athlete_id = None
            for link in a.get("links", []):
                athlete_id = athlete_id or ref_id(link.get("href"), "id")
            for note in (a.get("notes") or {}).get("items", []):
                athlete_id = athlete_id or ref_id((note.get("injury") or {}).get("$ref"), "athletes")
            if not athlete_id:
                continue
            details = inj.get("details") or {}
            ret = details.get("returnDate")
            out.append(
                {
                    "espn_athlete_id": athlete_id,
                    "full_name": a.get("displayName"),
                    "first_name": a.get("firstName"),
                    "last_name": a.get("lastName"),
                    "position": (a.get("position") or {}).get("abbreviation"),
                    "espn_team_id": (a.get("team") or {}).get("id") or team.get("id"),
                    "status": inj.get("status"),
                    "injury_type": details.get("type"),
                    "detail": details.get("detail"),
                    "side": details.get("side"),
                    "return_date": date.fromisoformat(ret) if ret else None,
                    "reported_at": parse_iso(inj.get("date")),
                    "note_id": str(inj["id"]) if inj.get("id") else None,
                    "comment": inj.get("shortComment"),
                }
            )
    return out


# --- core API --------------------------------------------------------------------------------------


def parse_odds(data: dict) -> list[dict]:
    """Game lines per book. Uses open/current/close blocks when present (≈2023+); otherwise the
    top-level fields, labeled phase='current'."""
    rows: list[dict] = []
    for item in data.get("items", []):
        book = book_name(item.get("provider") or {})
        home, away = item.get("homeTeamOdds") or {}, item.get("awayTeamOdds") or {}
        phases = [p for p in ("open", "current", "close") if item.get(p) or home.get(p) or away.get(p)]

        def add(phase, market, selection, ln, price, book=book):
            if price is not None or ln is not None:
                rows.append(
                    {"book": book, "phase": phase, "market": market, "selection": selection,
                     "line": ln, "price_american": price}
                )

        for phase in phases:
            for sel, side in (("home", home), ("away", away)):
                block = side.get(phase) or {}
                add(phase, "ml", sel, None, american((block.get("moneyLine") or {}).get("american")))
                add(phase, "spread", sel, line((block.get("pointSpread") or {}).get("american")),
                    american((block.get("spread") or {}).get("american")))
            tot = item.get(phase) or {}
            total_line = line((tot.get("total") or {}).get("american"))
            add(phase, "total", "over", total_line, american((tot.get("over") or {}).get("american")))
            add(phase, "total", "under", total_line, american((tot.get("under") or {}).get("american")))

        if not phases:
            spread = line(item.get("spread"))  # home team's line
            add("current", "ml", "home", None, american(home.get("moneyLine")))
            add("current", "ml", "away", None, american(away.get("moneyLine")))
            add("current", "spread", "home", spread, american(home.get("spreadOdds")))
            add("current", "spread", "away", -spread if spread is not None else None, american(away.get("spreadOdds")))
            total_line = line(item.get("overUnder"))
            add("current", "total", "over", total_line, american(item.get("overOdds")))
            add("current", "total", "under", total_line, american(item.get("underOdds")))
    return rows


def parse_prop_bets(data: dict) -> list[dict]:
    """Player/team/game props. Two-way "Total X" markets arrive as consecutive items with the same
    subject/type/line and no side label; ESPN lists Over first (verified against each player's
    milestone ladder, see tests). Single items (milestones, first basket, double-double) are side='yes'.
    """
    groups: OrderedDict[tuple, list[dict]] = OrderedDict()
    for it in data.get("items", []):
        if athlete := ref_id((it.get("athlete") or {}).get("$ref"), "athletes"):
            subject = f"athlete:{athlete}"
        elif team := ref_id((it.get("team") or {}).get("$ref"), "teams"):
            subject = f"team:{team}"
        else:
            subject = "game"
        odds = it.get("odds") or {}
        total = (odds.get("total") or {}).get("value")
        target = ((it.get("current") or {}).get("target") or {}).get("value")
        ln = line(total) if total not in (None, "") else (Decimal(str(target)) if target is not None else None)
        key = (book_name(it.get("provider") or {}), subject, it["type"]["name"], ln, total not in (None, ""))
        groups.setdefault(key, []).append(it)

    rows = []
    for (book, subject, prop_type, ln, two_way), items in groups.items():
        if two_way and len(items) == 2:
            sides = ["over", "under"]
        elif len(items) == 1:
            sides = ["yes"]
        else:
            sides = [f"opt{i + 1}" for i in range(len(items))]
        for side, it in zip(sides, items, strict=True):
            am = (it.get("odds") or {}).get("american") or {}
            rows.append(
                {
                    "book": book,
                    "subject_key": subject,
                    "prop_type": prop_type,
                    "side": side,
                    "line": ln,
                    "price_american": american(am.get("value")),
                    "open_price_american": american(am.get("open")),
                    "source_updated_at": parse_iso(it.get("lastUpdated")),
                }
            )
    return rows
