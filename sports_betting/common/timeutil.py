from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

# US league schedules (and Kalshi tickers) are keyed by Eastern-time game date.
ET = ZoneInfo("America/New_York")


def utcnow() -> datetime:
    return datetime.now(UTC)


def parse_iso(value: str | None) -> datetime | None:
    """Parse ESPN/Kalshi timestamps such as '2026-12-06T00:30Z' or '2026-12-01T03:31:23.446334Z'."""
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def et_date(dt: datetime) -> date:
    return dt.astimezone(ET).date()


def et_day_bounds(d: date) -> tuple[datetime, datetime]:
    """UTC [start, end) of an Eastern-time calendar day."""
    start = datetime.combine(d, time(0), tzinfo=ET)
    return start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC)
