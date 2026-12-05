"""Reference entities shared by every sport. External keys live only in ExternalId."""

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    PrimaryKeyConstraint,
    SmallInteger,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from sports_betting.db.models.base import Base


class League(Base):
    __tablename__ = "league"
    __table_args__ = (UniqueConstraint("sport", "code"), {"schema": "ref"})

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    sport: Mapped[str] = mapped_column(String(32))  # basketball
    code: Mapped[str] = mapped_column(String(16))  # nba
    name: Mapped[str] = mapped_column(String(64))


class Season(Base):
    __tablename__ = "season"
    __table_args__ = (UniqueConstraint("league_id", "year", "season_type"), {"schema": "ref"})

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("ref.league.id"))
    year: Mapped[int] = mapped_column(SmallInteger)  # ESPN convention: year the season ends (2026-27 -> 2027)
    season_type: Mapped[int] = mapped_column(SmallInteger)  # ESPN: 1 pre, 2 regular, 3 post, 5 play-in
    label: Mapped[str | None] = mapped_column(String(32))


class Venue(Base):
    __tablename__ = "venue"
    __table_args__ = {"schema": "ref"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    city: Mapped[str | None] = mapped_column(String(64))
    state: Mapped[str | None] = mapped_column(String(32))
    country: Mapped[str | None] = mapped_column(String(32))
    tz: Mapped[str | None] = mapped_column(String(48))
    lat: Mapped[float | None] = mapped_column(Numeric(9, 6))
    lon: Mapped[float | None] = mapped_column(Numeric(9, 6))
    elevation_m: Mapped[int | None] = mapped_column(Integer)
    indoor: Mapped[bool | None] = mapped_column(Boolean)


class Team(Base):
    __tablename__ = "team"
    __table_args__ = (UniqueConstraint("league_id", "abbr"), {"schema": "ref"})

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("ref.league.id"))
    abbr: Mapped[str] = mapped_column(String(8))  # canonical: league's official code (NBA tricode)
    location: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(64))
    venue_id: Mapped[int | None] = mapped_column(ForeignKey("ref.venue.id"))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Player(Base):
    __tablename__ = "player"
    __table_args__ = (Index("ix_player_league_norm_name", "league_id", "norm_name"), {"schema": "ref"})

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("ref.league.id"))
    full_name: Mapped[str] = mapped_column(String(96))
    norm_name: Mapped[str] = mapped_column(String(96))
    first_name: Mapped[str | None] = mapped_column(String(48))
    last_name: Mapped[str | None] = mapped_column(String(48))
    position: Mapped[str | None] = mapped_column(String(8))
    birth_date: Mapped[date | None] = mapped_column(Date)
    height_in: Mapped[float | None] = mapped_column(Numeric(4, 1))
    weight_lb: Mapped[float | None] = mapped_column(Numeric(5, 1))
    team_id: Mapped[int | None] = mapped_column(ForeignKey("ref.team.id"))  # latest known team
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ExternalId(Base):
    """Maps a source's key (ESPN id, Kalshi code/UUID, NBA stats id...) to our entity id."""

    __tablename__ = "external_id"
    __table_args__ = (
        PrimaryKeyConstraint("entity_type", "source", "external_key"),
        Index("ix_external_id_entity", "entity_type", "entity_id", "source"),
        {"schema": "ref"},
    )

    entity_type: Mapped[str] = mapped_column(String(16))  # team|player|game|venue
    source: Mapped[str] = mapped_column(String(32))  # espn|espn_abbr|kalshi|kalshi_uuid|nba_stats
    external_key: Mapped[str] = mapped_column(String(128))
    entity_id: Mapped[int] = mapped_column(Integer)
