"""Find-or-create helpers that turn source records into our entity ids."""

from datetime import date, datetime, timedelta

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from sports_betting.common.timeutil import et_day_bounds, utcnow
from sports_betting.db.models import Game, Player, Season, Venue
from sports_betting.db.repo import upsert
from sports_betting.ingest.resolve.ids import link, lookup, norm_name


def season_id(session: Session, league_id: int, year: int, season_type: int, label: str | None = None) -> int:
    upsert(
        session,
        Season,
        [{"league_id": league_id, "year": year, "season_type": season_type, "label": label}],
        ["league_id", "year", "season_type"],
    )
    return session.scalar(
        select(Season.id).where(
            Season.league_id == league_id, Season.year == year, Season.season_type == season_type
        )
    )


def venue_id(session: Session, source: str, key: str, **fields) -> int:
    vid = lookup(session, "venue", source, key)
    if vid is None:
        v = Venue(**fields)
        session.add(v)
        session.flush()
        link(session, "venue", source, key, v.id)
        return v.id
    return vid


def upsert_player(session: Session, league_id: int, source: str, key: str | int, full_name: str, **fields) -> int:
    """Create or refresh a player by external key. None-valued fields never overwrite stored values."""
    pid = lookup(session, "player", source, key)
    fields = {k: v for k, v in fields.items() if v is not None}
    if pid is None:
        p = Player(league_id=league_id, full_name=full_name, norm_name=norm_name(full_name), updated_at=utcnow(), **fields)
        session.add(p)
        session.flush()
        link(session, "player", source, key, p.id)
        return p.id
    p = session.get(Player, pid)
    p.full_name, p.norm_name, p.updated_at = full_name, norm_name(full_name), utcnow()
    for k, v in fields.items():
        setattr(p, k, v)
    return pid


def match_player_by_name(session: Session, league_id: int, name: str, team_id: int | None) -> int | None:
    """Unique name match, preferring the given team when the name is ambiguous."""
    cands = session.execute(
        select(Player.id, Player.team_id).where(Player.league_id == league_id, Player.norm_name == norm_name(name))
    ).all()
    if len(cands) == 1:
        return cands[0].id
    on_team = [c.id for c in cands if team_id is not None and c.team_id == team_id]
    return on_team[0] if len(on_team) == 1 else None


def find_game(session: Session, league_id: int, et_day: date, team_ids: set[int]) -> int | None:
    start, end = et_day_bounds(et_day)
    a, b = sorted(team_ids)
    return session.scalar(
        select(Game.id).where(
            Game.league_id == league_id,
            Game.scheduled_at >= start,
            Game.scheduled_at < end,
            ((Game.home_team_id == a) & (Game.away_team_id == b)) | ((Game.home_team_id == b) & (Game.away_team_id == a)),
        )
    )


def upcoming_games(session: Session, league_id: int, now: datetime, until: datetime) -> list[Game]:
    """Games not yet started (or delayed) whose tip is before `until`."""
    return list(
        session.scalars(
            select(Game)
            .where(and_(Game.league_id == league_id, Game.state == "pre", Game.scheduled_at < until))
            # a game still 'pre' hours after its tip time was postponed; don't treat it as upcoming
            .where(Game.scheduled_at > now - timedelta(hours=3))
            .order_by(Game.scheduled_at)
        )
    )


def ensure_player(session: Session, league_id: int, source: str, key: str | int, full_name: str,
                  team_id: int | None) -> int:
    """Find a player by external key or create one. Unlike upsert_player, never modifies an existing
    player, so loading old box scores can't overwrite a player's current team."""
    pid = lookup(session, "player", source, key)
    if pid is not None:
        return pid
    return upsert_player(session, league_id, source, key, full_name, team_id=team_id)


def find_game_near(session: Session, league_id: int, when: datetime, team_ids: set[int],
                   max_days: int = 3) -> int | None:
    """Nearest game between the two teams within max_days of `when` (for rescheduled games whose
    market keeps the original date)."""
    a, b = sorted(team_ids)
    return session.scalar(
        select(Game.id).where(
            Game.league_id == league_id,
            Game.scheduled_at.between(when - timedelta(days=max_days), when + timedelta(days=max_days)),
            ((Game.home_team_id == a) & (Game.away_team_id == b)) | ((Game.home_team_id == b) & (Game.away_team_id == a)),
            Game.status_name.not_in(("STATUS_POSTPONED", "STATUS_CANCELED")),
        ).order_by(func.abs(func.extract("epoch", Game.scheduled_at - when))).limit(1)
    )
