"""Live model outputs: every prediction made and every bet proposed from it (proposals are not orders;
execution is a separate, later module)."""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column

from sports_betting.db.models.base import Base


class Prediction(Base):
    __tablename__ = "prediction"
    __table_args__ = (Index("ix_prediction_game_as_of", "game_id", "as_of"), {"schema": "model"})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(32))
    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    p_home: Mapped[Decimal] = mapped_column(Numeric(7, 6))
    market_p_home: Mapped[Decimal | None] = mapped_column(Numeric(7, 6))


class Proposal(Base):
    __tablename__ = "proposal"
    __table_args__ = (Index("ix_proposal_game_created", "game_id", "created_at"), {"schema": "model"})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("model.prediction.id"))
    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    venue: Mapped[str] = mapped_column(String(16))
    market_id: Mapped[int] = mapped_column(ForeignKey("snap.exchange_market.id"))
    ticker: Mapped[str] = mapped_column(String(96))
    team_id: Mapped[int] = mapped_column(ForeignKey("ref.team.id"))
    p_win: Mapped[Decimal] = mapped_column(Numeric(7, 6))
    ask: Mapped[Decimal] = mapped_column(Numeric(6, 4))
    quote_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    cost: Mapped[Decimal] = mapped_column(Numeric(7, 5))  # ask + fee per contract
    ev: Mapped[Decimal] = mapped_column(Numeric(8, 5))
    kelly: Mapped[Decimal] = mapped_column(Numeric(8, 5))
    stake: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    contracts: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="proposed")  # proposed|approved|rejected|placed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
