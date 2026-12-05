"""Load parsed ESPN payloads into the DB. Registered by (source, endpoint) for live runs and replays."""

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from sports_betting.db.models import BookOddsSnapshot, Game, InjurySnapshot, PropSnapshot
from sports_betting.db.repo import append_if_changed
from sports_betting.ingest.pipeline import Fetched, handler
from sports_betting.ingest.resolve import entities
from sports_betting.ingest.resolve.ids import league_id, link, lookup
from sports_betting.ingest.sources.espn import parse


def _league(s: Session, f: Fetched) -> int:
    return league_id(s, f.ctx["sport"], f.ctx["league"])


@handler("espn", "scoreboard")
def load_scoreboard(s: Session, f: Fetched) -> dict:
    lid = _league(s, f)
    n_new = n_upd = n_skip = 0
    for g in parse.parse_scoreboard(f.data):
        home = lookup(s, "team", "espn", g["home_team_espn_id"])
        away = lookup(s, "team", "espn", g["away_team_espn_id"])
        if home is None or away is None:  # exhibition / All-Star teams
            n_skip += 1
            continue
        fields = {
            "league_id": lid,
            "season_id": entities.season_id(s, lid, g["season_year"], g["season_type"], g["season_label"]),
            "scheduled_at": g["scheduled_at"],
            "venue_id": entities.venue_id(s, "espn", g["venue"].pop("espn_id"), **g["venue"]) if g["venue"] else None,
            "neutral_site": g["neutral_site"],
            "home_team_id": home,
            "away_team_id": away,
            "state": g["state"],
            "status_name": g["status_name"],
            "status_detail": g["status_detail"],
            "period": g["period"],
            "home_score": g["home_score"],
            "away_score": g["away_score"],
            "updated_at": f.fetched_at,
        }
        gid = lookup(s, "game", "espn", g["event_id"])
        if gid is None:
            game = Game(**fields)
            s.add(game)
            s.flush()
            link(s, "game", "espn", g["event_id"], game.id)
            n_new += 1
        else:
            s.execute(update(Game).where(Game.id == gid).values(**fields))
            n_upd += 1
    return {"games_new": n_new, "games_updated": n_upd, "games_skipped": n_skip}


@handler("espn", "roster")
def load_roster(s: Session, f: Fetched) -> dict:
    lid = _league(s, f)
    team_id = lookup(s, "team", "espn", f.ctx["espn_team_id"])
    athletes = parse.parse_roster(f.data)
    for a in athletes:
        entities.upsert_player(s, lid, "espn", a.pop("espn_id"), a.pop("full_name"), team_id=team_id, **a)
    return {"players": len(athletes)}


@handler("espn", "injuries")
def load_injuries(s: Session, f: Fetched) -> dict:
    lid = _league(s, f)
    source = f"espn:{f.ctx['league']}"
    rows = []
    for r in parse.parse_injuries(f.data):
        team_id = lookup(s, "team", "espn", r["espn_team_id"]) if r["espn_team_id"] else None
        pid = entities.upsert_player(
            s, lid, "espn", r["espn_athlete_id"], r["full_name"],
            first_name=r["first_name"], last_name=r["last_name"], position=r["position"], team_id=team_id,
        )
        rows.append({
            "source": source, "player_id": pid, "team_id": team_id,
            **{k: r[k] for k in ("status", "injury_type", "detail", "side", "return_date",
                                 "reported_at", "note_id", "comment")},
        })
    return append_if_changed(
        s, InjurySnapshot, rows,
        key=("source", "player_id"),
        compare=("status", "injury_type", "detail", "side", "return_date", "note_id"),
        scope=InjurySnapshot.source == source,
        observed_at=f.fetched_at, fetch_id=f.fetch_id,
    )


def _game_for_event(s: Session, f: Fetched) -> int:
    gid = lookup(s, "game", "espn", f.ctx["event_id"])
    if gid is None:
        raise LookupError(f"ESPN event {f.ctx['event_id']} not loaded; fetch its scoreboard first")
    return gid


@handler("espn", "odds")
def load_odds(s: Session, f: Fetched) -> dict:
    gid = _game_for_event(s, f)
    rows = [{"game_id": gid, **r} for r in parse.parse_odds(f.data)]
    return append_if_changed(
        s, BookOddsSnapshot, rows,
        key=("game_id", "book", "phase", "market", "selection"),
        compare=("line", "price_american"),
        scope=BookOddsSnapshot.game_id == gid,
        observed_at=f.fetched_at, fetch_id=f.fetch_id,
    )


@handler("espn", "prop_bets")
def load_prop_bets(s: Session, f: Fetched) -> dict:
    gid = _game_for_event(s, f)
    rows = parse.parse_prop_bets(f.data)
    books = {r["book"] for r in rows}
    player_cache: dict[str, int | None] = {}
    for r in rows:
        r["game_id"] = gid
        if r["subject_key"].startswith("athlete:"):
            espn_id = r["subject_key"].split(":", 1)[1]
            if espn_id not in player_cache:
                player_cache[espn_id] = lookup(s, "player", "espn", espn_id)
            r["player_id"] = player_cache[espn_id]
    result = append_if_changed(
        s, PropSnapshot, rows,
        key=("game_id", "book", "subject_key", "prop_type", "line", "side"),
        compare=("price_american", "open_price_american"),
        scope=(PropSnapshot.game_id == gid) & PropSnapshot.book.in_(books),
        observed_at=f.fetched_at, fetch_id=f.fetch_id,
    )
    result["unresolved_players"] = sum(1 for v in player_cache.values() if v is None)
    return result


def resolve_prop_players(s: Session) -> int:
    """Backfill prop_snapshot.player_id for athletes we learned about after the snapshot was taken."""
    subjects = s.scalars(
        select(PropSnapshot.subject_key)
        .where(PropSnapshot.player_id.is_(None), PropSnapshot.subject_key.like("athlete:%"))
        .distinct()
    ).all()
    n = 0
    for subject in subjects:
        pid = lookup(s, "player", "espn", subject.split(":", 1)[1])
        if pid is not None:
            n += s.execute(
                update(PropSnapshot)
                .where(PropSnapshot.subject_key == subject, PropSnapshot.player_id.is_(None))
                .values(player_id=pid)
            ).rowcount
    return n
