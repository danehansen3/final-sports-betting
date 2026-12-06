"""Point-in-time snapshots. Rows are append-only and keyed by observed_at (when we saw the value).

Rows are written only when a value changes (see db.repo.append_if_changed). A "tombstone" row, whose
value columns are all NULL, records that a previously present key disappeared (e.g. a player dropped
off the injury report or a prop was pulled). The value at time t is the latest row with observed_at <= t.
"""

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    PrimaryKeyConstraint,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from sports_betting.db.models.base import Base

FETCH_FK = "raw.fetch_log.id"


class InjurySnapshot(Base):
    __tablename__ = "injury_snapshot"
    __table_args__ = (
        Index("ix_injury_snapshot_player_observed", "player_id", "observed_at"),
        {"schema": "snap"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    fetch_id: Mapped[int] = mapped_column(ForeignKey(FETCH_FK))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(32))
    player_id: Mapped[int] = mapped_column(ForeignKey("ref.player.id"))
    team_id: Mapped[int | None] = mapped_column(ForeignKey("ref.team.id"))
    status: Mapped[str | None] = mapped_column(String(32))  # Out, Day-To-Day, Questionable...; NULL = removed
    injury_type: Mapped[str | None] = mapped_column(String(48))
    detail: Mapped[str | None] = mapped_column(String(64))
    side: Mapped[str | None] = mapped_column(String(16))
    return_date: Mapped[date | None] = mapped_column(Date)
    reported_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    note_id: Mapped[str | None] = mapped_column(String(32))
    comment: Mapped[str | None] = mapped_column(Text)


class BookOddsSnapshot(Base):
    __tablename__ = "book_odds_snapshot"
    __table_args__ = (
        Index("ix_book_odds_snapshot_game_market_observed", "game_id", "market", "observed_at"),
        {"schema": "snap"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    fetch_id: Mapped[int] = mapped_column(ForeignKey(FETCH_FK))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    book: Mapped[str] = mapped_column(String(48))
    phase: Mapped[str] = mapped_column(String(8))  # open|current|close (as labeled by the source)
    market: Mapped[str] = mapped_column(String(8))  # ml|spread|total
    selection: Mapped[str] = mapped_column(String(8))  # home|away|over|under
    line: Mapped[Decimal | None] = mapped_column(Numeric(6, 1))  # spread for the selection / total points
    price_american: Mapped[int | None] = mapped_column(Integer)


class PropSnapshot(Base):
    __tablename__ = "prop_snapshot"
    __table_args__ = (
        Index("ix_prop_snapshot_game_subject_observed", "game_id", "subject_key", "observed_at"),
        Index("ix_prop_snapshot_player_observed", "player_id", "observed_at"),
        {"schema": "snap"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    fetch_id: Mapped[int] = mapped_column(ForeignKey(FETCH_FK))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    game_id: Mapped[int] = mapped_column(ForeignKey("game.game.id"))
    book: Mapped[str] = mapped_column(String(48))
    subject_key: Mapped[str] = mapped_column(String(48))  # athlete:<espn id> | team:<espn id> | game
    player_id: Mapped[int | None] = mapped_column(ForeignKey("ref.player.id"))  # filled once resolvable
    prop_type: Mapped[str] = mapped_column(String(64))  # source label, e.g. "Total Points"
    side: Mapped[str] = mapped_column(String(8))  # over|under|yes|opt<n>
    line: Mapped[Decimal | None] = mapped_column(Numeric(6, 1))
    price_american: Mapped[int | None] = mapped_column(Integer)
    open_price_american: Mapped[int | None] = mapped_column(Integer)
    source_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ExchangeMarket(Base):
    __tablename__ = "exchange_market"
    __table_args__ = (
        UniqueConstraint("venue", "ticker"),
        Index("ix_exchange_market_game", "game_id"),
        Index("ix_exchange_market_event", "venue", "event_ticker"),
        {"schema": "snap"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    venue: Mapped[str] = mapped_column(String(16))  # kalshi|polymarket
    ticker: Mapped[str] = mapped_column(String(96))
    event_ticker: Mapped[str] = mapped_column(String(96))
    series_ticker: Mapped[str] = mapped_column(String(48))
    market_kind: Mapped[str] = mapped_column(String(32))  # game_winner|spread|total|player_pts|...
    title: Mapped[str | None] = mapped_column(Text)
    yes_sub_title: Mapped[str | None] = mapped_column(String(128))
    game_id: Mapped[int | None] = mapped_column(ForeignKey("game.game.id"))
    team_id: Mapped[int | None] = mapped_column(ForeignKey("ref.team.id"))
    player_id: Mapped[int | None] = mapped_column(ForeignKey("ref.player.id"))
    strike_type: Mapped[str | None] = mapped_column(String(16))
    floor_strike: Mapped[Decimal | None] = mapped_column(Numeric(8, 2))
    cap_strike: Mapped[Decimal | None] = mapped_column(Numeric(8, 2))
    status: Mapped[str | None] = mapped_column(String(16))
    result: Mapped[str | None] = mapped_column(String(16))
    open_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    close_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rules_primary: Mapped[str | None] = mapped_column(Text)
    extra: Mapped[dict] = mapped_column(JSONB, default=dict)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ExchangeQuoteSnapshot(Base):
    __tablename__ = "exchange_quote_snapshot"
    __table_args__ = (
        Index("ix_exchange_quote_snapshot_market_observed", "market_id", "observed_at"),
        {"schema": "snap"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    fetch_id: Mapped[int] = mapped_column(ForeignKey(FETCH_FK))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    market_id: Mapped[int] = mapped_column(ForeignKey("snap.exchange_market.id"))
    status: Mapped[str | None] = mapped_column(String(16))
    yes_bid: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))  # dollars per $1 contract
    yes_ask: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    no_bid: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    no_ask: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    yes_bid_size: Mapped[Decimal | None] = mapped_column(Numeric(16, 2))
    yes_ask_size: Mapped[Decimal | None] = mapped_column(Numeric(16, 2))
    last_price: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    volume: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    volume_24h: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    open_interest: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))


class ExchangeCandle(Base):
    """Exchange price history (e.g. Kalshi hourly candlesticks); period_end is when the bar closed."""

    __tablename__ = "exchange_candle"
    __table_args__ = (
        PrimaryKeyConstraint("market_id", "interval_min", "period_end"),
        {"schema": "snap"},
    )

    market_id: Mapped[int] = mapped_column(ForeignKey("snap.exchange_market.id"))
    interval_min: Mapped[int] = mapped_column(SmallInteger)
    period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    price_open: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    price_high: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    price_low: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    price_close: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    price_mean: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    yes_bid_close: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    yes_ask_close: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    volume: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    open_interest: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    fetch_id: Mapped[int | None] = mapped_column(ForeignKey("raw.fetch_log.id"))


class ExchangeTrade(Base):
    """Individual exchange fills (Kalshi trade tape). taker_side is the side the aggressor bought: 'yes'
    means a resting YES-sell (or NO-bid) was lifted, 'no' means a resting YES bid was hit. Used to
    backtest resting (maker) orders: who would have filled us, at what price, and what happened next."""

    __tablename__ = "exchange_trade"
    __table_args__ = (
        Index("ix_exchange_trade_market_time", "market_id", "traded_at"),
        {"schema": "snap"},
    )

    trade_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("snap.exchange_market.id"))
    traded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    yes_price: Mapped[Decimal] = mapped_column(Numeric(6, 4))
    count: Mapped[Decimal] = mapped_column(Numeric(18, 2))
    taker_side: Mapped[str] = mapped_column(String(3))
    fetch_id: Mapped[int | None] = mapped_column(ForeignKey("raw.fetch_log.id"))
