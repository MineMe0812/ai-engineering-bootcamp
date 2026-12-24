
from datetime import datetime

from sqlalchemy import (
    String,
    Float,
    DateTime,
    UniqueConstraint,
    Index,
)
from sqlalchemy.orm import Mapped, mapped_column

from models import Base

from sqlalchemy import (
    String,
    Float,
    DateTime,
    UniqueConstraint,
    Index,
)

class OHLCVCandle(Base):
    __tablename__ = "ohlcv_candles"

    __table_args__ = (
        UniqueConstraint(
            "exchange",
            "symbol",
            "timeframe",
            "timestamp",
            name="uq_ohlcv_candle"
        ),
        Index("ix_ohlcv_symbol_timestamp", "symbol", "timestamp"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    exchange: Mapped[str] = mapped_column(String(30))
    symbol: Mapped[str] = mapped_column(String(20))
    timeframe: Mapped[str] = mapped_column(String(10))

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False
    )

    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, nullable=False)

class MarketTrade(Base):
    __tablename__ = "market_trades"

    __table_args__ = (
        UniqueConstraint(
            "exchange",
            "symbol",
            "trade_id",
            name="uq_market_trade"
        ),
        Index(
            "ix_market_trade_symbol_timestamp",
            "symbol",
            "timestamp"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    exchange: Mapped[str] = mapped_column(String(30))
    symbol: Mapped[str] = mapped_column(String(20))
    trade_id: Mapped[str] = mapped_column(String(40))

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False
    )

    price: Mapped[float] = mapped_column(Float, nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    side: Mapped[str] = mapped_column(String(10), nullable=False)

class OrderBookSnapshot(Base):
    __tablename__ = "order_book_snapshots"

    __table_args__ = (
        Index(
            "ix_order_book_symbol_timestamp",
            "symbol",
            "timestamp"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    exchange: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    symbol: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False
    )

    best_bid: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    best_ask: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    mid_price: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    bid_ask_spread: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    spread_bps: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    bid_volume: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    ask_volume: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    order_book_imbalance: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )
