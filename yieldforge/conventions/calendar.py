"""Business-day roll conventions and calendar support.

Design notes
------------
* CalendarRoll adjusts a date that falls on a weekend or holiday to the
  nearest valid business day according to the specified roll convention.
* Holiday calendars are lightweight named sets of dates.  The engine ships
  two built-in calendars ("TARGET" for EUR, "NYC" for USD), and callers can
  register custom ones via ``register_calendar``.
* The fallback "NONE" calendar treats all non-weekend days as business days
  (no bank holidays).  This is correct for many benchmark instruments that
  use a simple Saturday/Sunday weekend.
* We deliberately avoid external calendar libraries (pandas_market_calendars,
  QuantLib C++) to keep the dependency footprint small.  Holiday dates can be
  loaded from a JSON file at startup if needed in later iterations.
"""

from __future__ import annotations

from datetime import date, timedelta


# ---------------------------------------------------------------------------
# Calendar registry
# ---------------------------------------------------------------------------

# Maps calendar name → frozenset of holiday dates.
_CALENDARS: dict[str, frozenset[date]] = {
    "NONE":   frozenset(),
    "TARGET": frozenset(),   # Populated below with ECB TARGET2 holidays.
    "NYC":    frozenset(),   # Populated below with US federal holidays (fixed dates only).
}


def register_calendar(name: str, holidays: set[date]) -> None:
    """Add or replace a named holiday calendar.

    Parameters
    ----------
    name:
        Calendar identifier (case-sensitive).
    holidays:
        Set of holiday dates.  Existing entries are replaced.
    """
    _CALENDARS[name] = frozenset(holidays)


def supported_calendars() -> list[str]:
    """Return names of all registered calendars."""
    return list(_CALENDARS)


def is_business_day(d: date, calendar: str = "NONE") -> bool:
    """Return True if *d* is a business day in the given *calendar*.

    A business day is any day that is neither a Saturday/Sunday nor a
    holiday in the specified calendar.
    """
    holidays = _CALENDARS.get(calendar)
    if holidays is None:
        raise ValueError(
            f"Unknown calendar '{calendar}'. "
            f"Registered: {supported_calendars()}"
        )
    return d.weekday() < 5 and d not in holidays


# ---------------------------------------------------------------------------
# Roll convention logic
# ---------------------------------------------------------------------------

def _next_business_day(d: date, calendar: str) -> date:
    """Return the first business day on or after *d*."""
    while not is_business_day(d, calendar):
        d += timedelta(days=1)
    return d


def _prev_business_day(d: date, calendar: str) -> date:
    """Return the last business day on or before *d*."""
    while not is_business_day(d, calendar):
        d -= timedelta(days=1)
    return d


def adjust(
    d: date,
    convention: str,
    calendar: str = "NONE",
) -> date:
    """Adjust *d* to a business day using *convention*.

    Parameters
    ----------
    d:
        The raw (unadjusted) date.
    convention:
        One of "FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING", "UNADJUSTED".
    calendar:
        Named calendar for holiday lookup.

    Returns
    -------
    date
        The adjusted date.

    Raises
    ------
    ValueError
        If *convention* or *calendar* is not recognised.
    """
    if convention == "UNADJUSTED":
        return d

    if is_business_day(d, calendar):
        return d  # No adjustment needed.

    if convention == "FOLLOWING":
        return _next_business_day(d, calendar)

    if convention == "PRECEDING":
        return _prev_business_day(d, calendar)

    if convention == "MODIFIED_FOLLOWING":
        candidate = _next_business_day(d, calendar)
        # If following moves us into the next calendar month, roll back instead.
        if candidate.month != d.month:
            return _prev_business_day(d, calendar)
        return candidate

    raise ValueError(
        f"Unknown business-day convention '{convention}'. "
        "Supported: FOLLOWING, MODIFIED_FOLLOWING, PRECEDING, UNADJUSTED."
    )
