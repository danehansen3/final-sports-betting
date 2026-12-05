from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    PrimaryKeyConstraint,
    SmallInteger,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from sports_betting.db.models.base import Base


class Game(Base):
    __tablename__ = "game"
    __table_args__ = (Index("ix_game_league_scheduled_at", "league_id", "scheduled_at"), {"schema": "game"})

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("ref.league.id"))
    season_id: Mapped[int] = mapped_column(ForeignKey("ref.season.id"))
    scheduled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    venue_id: Mapped[int | None] = mapped_column(ForeignKey("ref.venue.id"))
    neutral_site: Mapped[bool] = mapped_column(Boolean, default=False)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("ref.team.id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("ref.team.id"))
    state: Mapped[str] = mapped_column(String(8))  # pre|in|post
    status_name: Mapped[str | None] = mapped_column(String(32))  # STATUS_FINAL, STATUS_POSTPONED, ...
    status_detail: Mapped[str | None] = mapped_column(String(96))
    period: Mapped[int | None] = mapped_column(SmallInteger)
    home_score: Mapped[int | None] = mapped_column(SmallInteger)
    away_score: Mapped[int | None] = mapped_column(SmallInteger)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class TeamBox(Base):
    """One team's box score in one game, per source (espn, nba_stats) so sources can be compared."""

    __tablename__ = "team_box"
    __table_args__ = (
        PrimaryKeyConstraint("game_id", "team_id", "source"),
        Index("ix_team_box_team", "team_id", "game_id"),
        {"schema": "game"},
    )

    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("ref.team.id"))
    source: Mapped[str] = mapped_column(String(16))
    is_home: Mapped[bool] = mapped_column(Boolean)
    minutes: Mapped[int | None] = mapped_column(SmallInteger)
    pts: Mapped[int | None] = mapped_column(SmallInteger)
    fgm: Mapped[int | None] = mapped_column(SmallInteger)
    fga: Mapped[int | None] = mapped_column(SmallInteger)
    fg3m: Mapped[int | None] = mapped_column(SmallInteger)
    fg3a: Mapped[int | None] = mapped_column(SmallInteger)
    ftm: Mapped[int | None] = mapped_column(SmallInteger)
    fta: Mapped[int | None] = mapped_column(SmallInteger)
    oreb: Mapped[int | None] = mapped_column(SmallInteger)
    dreb: Mapped[int | None] = mapped_column(SmallInteger)
    reb: Mapped[int | None] = mapped_column(SmallInteger)
    ast: Mapped[int | None] = mapped_column(SmallInteger)
    stl: Mapped[int | None] = mapped_column(SmallInteger)
    blk: Mapped[int | None] = mapped_column(SmallInteger)
    tov: Mapped[int | None] = mapped_column(SmallInteger)  # includes team turnovers
    pf: Mapped[int | None] = mapped_column(SmallInteger)
    extra: Mapped[dict] = mapped_column(JSONB, default=dict)
    fetch_id: Mapped[int | None] = mapped_column(ForeignKey("raw.fetch_log.id"))


class PlayerBox(Base):
    __tablename__ = "player_box"
    __table_args__ = (
        PrimaryKeyConstraint("game_id", "player_id", "source"),
        Index("ix_player_box_player", "player_id", "game_id"),
        {"schema": "game"},
    )

    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    player_id: Mapped[int] = mapped_column(ForeignKey("ref.player.id"))
    source: Mapped[str] = mapped_column(String(16))
    team_id: Mapped[int] = mapped_column(ForeignKey("ref.team.id"))
    starter: Mapped[bool | None] = mapped_column(Boolean)
    did_not_play: Mapped[bool] = mapped_column(Boolean, default=False)
    dnp_reason: Mapped[str | None] = mapped_column(String(96))
    minutes: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    pts: Mapped[int | None] = mapped_column(SmallInteger)
    fgm: Mapped[int | None] = mapped_column(SmallInteger)
    fga: Mapped[int | None] = mapped_column(SmallInteger)
    fg3m: Mapped[int | None] = mapped_column(SmallInteger)
    fg3a: Mapped[int | None] = mapped_column(SmallInteger)
    ftm: Mapped[int | None] = mapped_column(SmallInteger)
    fta: Mapped[int | None] = mapped_column(SmallInteger)
    oreb: Mapped[int | None] = mapped_column(SmallInteger)
    dreb: Mapped[int | None] = mapped_column(SmallInteger)
    reb: Mapped[int | None] = mapped_column(SmallInteger)
    ast: Mapped[int | None] = mapped_column(SmallInteger)
    stl: Mapped[int | None] = mapped_column(SmallInteger)
    blk: Mapped[int | None] = mapped_column(SmallInteger)
    tov: Mapped[int | None] = mapped_column(SmallInteger)
    pf: Mapped[int | None] = mapped_column(SmallInteger)
    plus_minus: Mapped[int | None] = mapped_column(SmallInteger)
    fetch_id: Mapped[int | None] = mapped_column(ForeignKey("raw.fetch_log.id"))


class BookLine(Base):
    """Historical sportsbook lines per game, as labeled by the source (no observation time):
    phase = open | close | last (last listed pre-game number when the source gives no open/close)."""

    __tablename__ = "book_line"
    __table_args__ = (
        PrimaryKeyConstraint("game_id", "book", "phase", "market", "selection"),
        {"schema": "game"},
    )

    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    book: Mapped[str] = mapped_column(String(48))
    phase: Mapped[str] = mapped_column(String(8))
    market: Mapped[str] = mapped_column(String(8))  # ml|spread|total
    selection: Mapped[str] = mapped_column(String(8))  # home|away|over|under
    line: Mapped[Decimal | None] = mapped_column(Numeric(6, 1))
    price_american: Mapped[int | None] = mapped_column(Integer)
    fetch_id: Mapped[int | None] = mapped_column(ForeignKey("raw.fetch_log.id"))
