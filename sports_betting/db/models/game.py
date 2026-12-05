from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, SmallInteger, String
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
