"""
Time and market calendar utilities.
"""
import pytz
from datetime import datetime, time, timedelta
from typing import Optional, List
import pandas as pd
import pandas_market_calendars as mcal


# US market timezone
ET = pytz.timezone('America/New_York')
UTC = pytz.UTC


class MarketCalendar:
    """Market calendar and time utilities for US equity options."""

    def __init__(self):
        self.calendar = mcal.get_calendar('NYSE')

    def is_market_open(self, dt: Optional[datetime] = None) -> bool:
        """Check if market is open at given datetime (default: now)."""
        if dt is None:
            dt = datetime.now(ET)
        elif dt.tzinfo is None:
            dt = ET.localize(dt)
        else:
            dt = dt.astimezone(ET)

        # Get schedule for the day
        schedule = self.calendar.schedule(
            start_date=dt.date(),
            end_date=dt.date()
        )

        if schedule.empty:
            return False

        market_open = schedule.iloc[0]['market_open'].tz_convert(ET)
        market_close = schedule.iloc[0]['market_close'].tz_convert(ET)

        return market_open <= dt <= market_close

    def get_market_hours(self, date: datetime) -> Optional[tuple]:
        """Get market open and close times for a given date."""
        schedule = self.calendar.schedule(
            start_date=date.date(),
            end_date=date.date()
        )

        if schedule.empty:
            return None

        market_open = schedule.iloc[0]['market_open'].tz_convert(ET)
        market_close = schedule.iloc[0]['market_close'].tz_convert(ET)

        return (market_open.to_pydatetime(), market_close.to_pydatetime())

    def is_trading_day(self, date: datetime) -> bool:
        """Check if given date is a trading day."""
        schedule = self.calendar.schedule(
            start_date=date.date(),
            end_date=date.date()
        )
        return not schedule.empty

    def get_trading_days(self, start_date: datetime, end_date: datetime) -> List[datetime]:
        """Get list of trading days between start and end dates."""
        schedule = self.calendar.schedule(
            start_date=start_date.date(),
            end_date=end_date.date()
        )
        return [dt.to_pydatetime().date() for dt in schedule.index]

    def next_trading_day(self, date: datetime) -> datetime:
        """Get next trading day after given date."""
        next_date = date + timedelta(days=1)
        schedule = self.calendar.schedule(
            start_date=next_date.date(),
            end_date=next_date.date() + timedelta(days=10)
        )

        if not schedule.empty:
            return schedule.index[0].to_pydatetime().date()

        # Fallback: keep incrementing
        for i in range(1, 15):
            candidate = date + timedelta(days=i)
            if self.is_trading_day(candidate):
                return candidate.date()

        raise ValueError(f"No trading day found after {date}")

    def previous_trading_day(self, date: datetime) -> datetime:
        """Get previous trading day before given date."""
        prev_date = date - timedelta(days=1)
        schedule = self.calendar.schedule(
            start_date=prev_date.date() - timedelta(days=10),
            end_date=prev_date.date()
        )

        if not schedule.empty:
            return schedule.index[-1].to_pydatetime().date()

        # Fallback: keep decrementing
        for i in range(1, 15):
            candidate = date - timedelta(days=i)
            if self.is_trading_day(candidate):
                return candidate.date()

        raise ValueError(f"No trading day found before {date}")

    def get_next_market_open(self, dt: Optional[datetime] = None) -> datetime:
        """Get next market open datetime."""
        if dt is None:
            dt = datetime.now(ET)
        elif dt.tzinfo is None:
            dt = ET.localize(dt)
        else:
            dt = dt.astimezone(ET)

        # Check if today is a trading day
        today_hours = self.get_market_hours(dt)

        if today_hours and dt < today_hours[0]:
            return today_hours[0]

        # Get next trading day
        next_day = self.next_trading_day(dt)
        next_hours = self.get_market_hours(datetime.combine(next_day, time()))

        if next_hours:
            return next_hours[0]

        raise ValueError(f"Cannot find next market open after {dt}")

    def get_next_market_close(self, dt: Optional[datetime] = None) -> datetime:
        """Get next market close datetime."""
        if dt is None:
            dt = datetime.now(ET)
        elif dt.tzinfo is None:
            dt = ET.localize(dt)
        else:
            dt = dt.astimezone(ET)

        # Check if today is a trading day
        today_hours = self.get_market_hours(dt)

        if today_hours and dt < today_hours[1]:
            return today_hours[1]

        # Get next trading day
        next_day = self.next_trading_day(dt)
        next_hours = self.get_market_hours(datetime.combine(next_day, time()))

        if next_hours:
            return next_hours[1]

        raise ValueError(f"Cannot find next market close after {dt}")

    def count_trading_days(self, start_date: datetime, end_date: datetime) -> int:
        """Count trading days between two dates (inclusive)."""
        schedule = self.calendar.schedule(
            start_date=start_date.date(),
            end_date=end_date.date()
        )
        return len(schedule)


def now_et() -> datetime:
    """Get current time in ET timezone."""
    return datetime.now(ET)


def now_utc() -> datetime:
    """Get current time in UTC."""
    return datetime.now(UTC)


def to_et(dt: datetime) -> datetime:
    """Convert datetime to ET timezone."""
    if dt.tzinfo is None:
        return ET.localize(dt)
    return dt.astimezone(ET)


def to_utc(dt: datetime) -> datetime:
    """Convert datetime to UTC."""
    if dt.tzinfo is None:
        return UTC.localize(dt)
    return dt.astimezone(UTC)


def parse_time_et(time_str: str) -> time:
    """Parse time string in HH:MM format."""
    return datetime.strptime(time_str, "%H:%M").time()


def combine_date_time_et(date: datetime, time_obj: time) -> datetime:
    """Combine date and time in ET timezone."""
    dt = datetime.combine(date.date() if isinstance(date, datetime) else date, time_obj)
    return ET.localize(dt)


def get_trading_day_of_week(dt: datetime) -> str:
    """Get day of week name (Monday, Tuesday, etc.)."""
    return dt.strftime('%A')


# Global market calendar instance
market_calendar = MarketCalendar()
