"""
Database schema and utilities using SQLAlchemy.
"""
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    Float,
    String,
    DateTime,
    Boolean,
    Text,
    Index,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

Base = declarative_base()


class Run(Base):
    """Backtest/live run metadata."""
    __tablename__ = 'runs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    mode = Column(String(20), nullable=False)  # 'backtest', 'paper', 'live'
    start_ts = Column(DateTime, nullable=False)
    end_ts = Column(DateTime)
    git_commit = Column(String(40))
    config_hash = Column(String(64))
    notes = Column(Text)

    __table_args__ = (
        Index('idx_runs_mode_start', 'mode', 'start_ts'),
    )


class OptionChainSnapshot(Base):
    """Option chain snapshots for backtesting."""
    __tablename__ = 'option_chain_snapshots'

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(DateTime, nullable=False)
    underlying = Column(String(10), nullable=False)
    expiry = Column(DateTime, nullable=False)
    strike = Column(Float, nullable=False)
    option_type = Column(String(4), nullable=False)  # 'call' or 'put'
    bid = Column(Float)
    ask = Column(Float)
    last = Column(Float)
    volume = Column(Integer)
    open_interest = Column(Integer)
    implied_vol = Column(Float)
    delta = Column(Float)
    gamma = Column(Float)
    theta = Column(Float)
    vega = Column(Float)
    rho = Column(Float)
    snapshot_ts = Column(DateTime, nullable=False)

    __table_args__ = (
        Index('idx_chain_date_underlying', 'date', 'underlying'),
        Index('idx_chain_expiry_strike', 'expiry', 'strike', 'option_type'),
    )


class Trade(Base):
    """Trade records."""
    __tablename__ = 'trades'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    open_ts = Column(DateTime, nullable=False)
    close_ts = Column(DateTime)
    underlying = Column(String(10), nullable=False)
    structure = Column(String(50), nullable=False)  # 'put_credit_spread', 'iron_condor'
    expiry = Column(DateTime, nullable=False)
    legs_json = Column(Text, nullable=False)  # JSON array of legs
    qty = Column(Integer, nullable=False)
    credit_open = Column(Float)  # Credit received on open
    debit_close = Column(Float)  # Debit paid on close
    pnl = Column(Float)
    pnl_pct = Column(Float)  # PnL as % of max risk
    exit_reason = Column(String(50))  # 'profit_target', 'stop_loss', 'time_exit', etc.
    risk_mult = Column(Float)  # ML risk multiplier at entry
    max_risk = Column(Float)  # Maximum loss potential
    dte_open = Column(Integer)
    dte_close = Column(Integer)

    __table_args__ = (
        Index('idx_trades_underlying', 'underlying'),
        Index('idx_trades_open_ts', 'open_ts'),
        Index('idx_trades_run_id', 'run_id'),
    )


class Position(Base):
    """Current position snapshots (for live trading)."""
    __tablename__ = 'positions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    ts = Column(DateTime, nullable=False)
    underlying = Column(String(10), nullable=False)
    structure = Column(String(50), nullable=False)
    expiry = Column(DateTime, nullable=False)
    legs_json = Column(Text, nullable=False)
    qty = Column(Integer, nullable=False)
    greeks_json = Column(Text)  # JSON of portfolio greeks
    open_risk = Column(Float)  # Current max risk
    mtm_pnl = Column(Float)  # Mark-to-market P&L
    dte = Column(Integer)
    is_open = Column(Boolean, default=True)

    __table_args__ = (
        Index('idx_positions_underlying', 'underlying'),
        Index('idx_positions_ts', 'ts'),
        Index('idx_positions_open', 'is_open'),
    )


class Event(Base):
    """System events and alerts."""
    __tablename__ = 'events'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    ts = Column(DateTime, nullable=False, default=datetime.utcnow)
    level = Column(String(20), nullable=False)  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    code = Column(String(50), nullable=False)
    message = Column(Text, nullable=False)
    payload_json = Column(Text)  # Additional JSON data

    __table_args__ = (
        Index('idx_events_ts', 'ts'),
        Index('idx_events_level', 'level'),
        Index('idx_events_code', 'code'),
    )


class KillSwitch(Base):
    """Kill switch status tracking."""
    __tablename__ = 'kill_switch'

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(DateTime, nullable=False, default=datetime.utcnow)
    is_active = Column(Boolean, nullable=False)
    trigger_reason = Column(String(100))
    triggered_by_event_id = Column(Integer)
    resume_ts = Column(DateTime)
    resumed_by = Column(String(50))


class Database:
    """Database interface."""

    def __init__(self, db_path: str, echo: bool = False, pool_size: int = 5):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file
            echo: If True, log all SQL statements
            pool_size: Connection pool size
        """
        self.db_path = db_path

        # Create directory if needed
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # Create engine
        if db_path == ":memory:":
            # In-memory database for testing
            self.engine = create_engine(
                "sqlite:///:memory:",
                echo=echo,
                connect_args={'check_same_thread': False},
                poolclass=StaticPool
            )
        else:
            self.engine = create_engine(
                f"sqlite:///{db_path}",
                echo=echo,
                connect_args={'check_same_thread': False}
            )

        # Create session factory
        self.SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine
        )

    def init_db(self):
        """Create all tables."""
        Base.metadata.create_all(bind=self.engine)

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    def close(self):
        """Close database connection."""
        self.engine.dispose()

    # Helper methods
    def create_run(
        self,
        mode: str,
        config_hash: str,
        git_commit: Optional[str] = None,
        notes: Optional[str] = None
    ) -> int:
        """Create a new run record."""
        with self.get_session() as session:
            run = Run(
                mode=mode,
                start_ts=datetime.utcnow(),
                config_hash=config_hash,
                git_commit=git_commit,
                notes=notes
            )
            session.add(run)
            session.commit()
            return run.id

    def end_run(self, run_id: int):
        """Mark a run as completed."""
        with self.get_session() as session:
            run = session.query(Run).filter(Run.id == run_id).first()
            if run:
                run.end_ts = datetime.utcnow()
                session.commit()

    def save_chain_snapshot(self, snapshots: List[Dict[str, Any]]):
        """Bulk save option chain snapshots."""
        with self.get_session() as session:
            for snap in snapshots:
                snapshot = OptionChainSnapshot(**snap)
                session.add(snapshot)
            session.commit()

    def get_chain_snapshot(
        self,
        date: datetime,
        underlying: str,
        expiry: datetime
    ) -> List[OptionChainSnapshot]:
        """Get option chain snapshot for a specific date, underlying, and expiry."""
        with self.get_session() as session:
            return session.query(OptionChainSnapshot).filter(
                OptionChainSnapshot.date == date,
                OptionChainSnapshot.underlying == underlying,
                OptionChainSnapshot.expiry == expiry
            ).all()

    def save_trade(self, trade_data: Dict[str, Any]) -> int:
        """Save a trade record."""
        with self.get_session() as session:
            # Convert legs to JSON string if needed
            if 'legs_json' in trade_data and isinstance(trade_data['legs_json'], (list, dict)):
                trade_data['legs_json'] = json.dumps(trade_data['legs_json'])

            trade = Trade(**trade_data)
            session.add(trade)
            session.commit()
            return trade.id

    def update_trade_close(
        self,
        trade_id: int,
        close_ts: datetime,
        debit_close: float,
        pnl: float,
        pnl_pct: float,
        exit_reason: str,
        dte_close: int
    ):
        """Update trade with close information."""
        with self.get_session() as session:
            trade = session.query(Trade).filter(Trade.id == trade_id).first()
            if trade:
                trade.close_ts = close_ts
                trade.debit_close = debit_close
                trade.pnl = pnl
                trade.pnl_pct = pnl_pct
                trade.exit_reason = exit_reason
                trade.dte_close = dte_close
                session.commit()

    def save_position(self, position_data: Dict[str, Any]) -> int:
        """Save a position snapshot."""
        with self.get_session() as session:
            # Convert JSON fields
            if 'legs_json' in position_data and isinstance(position_data['legs_json'], (list, dict)):
                position_data['legs_json'] = json.dumps(position_data['legs_json'])
            if 'greeks_json' in position_data and isinstance(position_data['greeks_json'], dict):
                position_data['greeks_json'] = json.dumps(position_data['greeks_json'])

            position = Position(**position_data)
            session.add(position)
            session.commit()
            return position.id

    def get_open_positions(self, run_id: Optional[int] = None) -> List[Position]:
        """Get all open positions."""
        with self.get_session() as session:
            query = session.query(Position).filter(Position.is_open == True)
            if run_id is not None:
                query = query.filter(Position.run_id == run_id)
            return query.all()

    def close_position(self, position_id: int):
        """Mark a position as closed."""
        with self.get_session() as session:
            position = session.query(Position).filter(Position.id == position_id).first()
            if position:
                position.is_open = False
                session.commit()

    def log_event(
        self,
        level: str,
        code: str,
        message: str,
        run_id: Optional[int] = None,
        payload: Optional[Dict[str, Any]] = None
    ) -> int:
        """Log an event."""
        with self.get_session() as session:
            event = Event(
                run_id=run_id,
                ts=datetime.utcnow(),
                level=level,
                code=code,
                message=message,
                payload_json=json.dumps(payload) if payload else None
            )
            session.add(event)
            session.commit()
            return event.id

    def activate_kill_switch(self, reason: str, event_id: Optional[int] = None):
        """Activate kill switch."""
        with self.get_session() as session:
            ks = KillSwitch(
                ts=datetime.utcnow(),
                is_active=True,
                trigger_reason=reason,
                triggered_by_event_id=event_id
            )
            session.add(ks)
            session.commit()

    def deactivate_kill_switch(self, resumed_by: str):
        """Deactivate kill switch."""
        with self.get_session() as session:
            # Get most recent active kill switch
            ks = session.query(KillSwitch).filter(
                KillSwitch.is_active == True
            ).order_by(KillSwitch.ts.desc()).first()

            if ks:
                ks.is_active = False
                ks.resume_ts = datetime.utcnow()
                ks.resumed_by = resumed_by
                session.commit()

    def is_kill_switch_active(self) -> bool:
        """Check if kill switch is currently active."""
        with self.get_session() as session:
            ks = session.query(KillSwitch).filter(
                KillSwitch.is_active == True
            ).order_by(KillSwitch.ts.desc()).first()

            return ks is not None

    def get_trades(
        self,
        run_id: Optional[int] = None,
        underlying: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Trade]:
        """Query trades with filters."""
        with self.get_session() as session:
            query = session.query(Trade)

            if run_id is not None:
                query = query.filter(Trade.run_id == run_id)
            if underlying is not None:
                query = query.filter(Trade.underlying == underlying)
            if start_date is not None:
                query = query.filter(Trade.open_ts >= start_date)
            if end_date is not None:
                query = query.filter(Trade.open_ts <= end_date)

            return query.order_by(Trade.open_ts).all()
