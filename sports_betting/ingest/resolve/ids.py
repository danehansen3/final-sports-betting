import re
import unicodedata

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from sports_betting.db.models import ExternalId, League

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def norm_name(name: str) -> str:
    """'Luka Dončić' -> 'luka doncic'; 'Jaren Jackson Jr.' -> 'jaren jackson'; "De'Aaron" -> 'deaaron'."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'`’]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    parts = [p for p in s.split() if p not in _SUFFIXES]
    return " ".join(parts)


def lookup(session: Session, entity_type: str, source: str, key: str | int) -> int | None:
    return session.scalar(
        select(ExternalId.entity_id).where(
            ExternalId.entity_type == entity_type,
            ExternalId.source == source,
            ExternalId.external_key == str(key),
        )
    )


def link(session: Session, entity_type: str, source: str, key: str | int, entity_id: int) -> None:
    session.execute(
        pg_insert(ExternalId)
        .values(entity_type=entity_type, source=source, external_key=str(key), entity_id=entity_id)
        .on_conflict_do_nothing()
    )


def league_id(session: Session, sport: str, code: str) -> int:
    lid = session.scalar(select(League.id).where(League.sport == sport, League.code == code))
    if lid is None:
        raise LookupError(f"league {sport}/{code} not seeded; run `sb seed`")
    return lid
