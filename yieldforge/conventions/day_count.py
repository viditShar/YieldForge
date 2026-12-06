"""Day-count fraction calculators.

Design notes
------------
* Strategy pattern: each convention is a separate class implementing the
  DayCountBase protocol.  Adding a new convention is adding one class;
  no existing code is touched.
* All methods are pure functions of their date inputs.  No state.
* The public entry point is ``day_count_fraction(convention, start, end, ...)``
  which dispatches to the right class.  Callers never instantiate calculators
  directly.
* Dates are stdlib ``datetime.date``.  No timezone handling needed; bond
  conventions operate on calendar dates only.

Conventions implemented
-----------------------
ACT/ACT ICMA  – ISMA Rule 251, used for most government bonds.
ACT/360       – used for money-market instruments and some corps.
ACT/365       – fixed 365-day year, common in GBP markets.
30/360 US     – ISDA 30/360, used for US corporate and muni bonds.
30E/360       – Eurobond (30E/360), used for EUR corporate bonds.
"""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal
from typing import Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Protocol (structural interface for all calculators)
# ---------------------------------------------------------------------------

@runtime_checkable
class DayCountBase(Protocol):
    """Every day-count calculator must implement ``fraction``."""

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        """Return the day-count fraction for the period [start, end).

        Parameters
        ----------
        start:
            Period start date (inclusive).
        end:
            Period end date (exclusive in most conventions).
        ref_start, ref_end:
            Reference period start/end required by ACT/ACT ICMA to define
            the quasi-coupon period.  Ignored by other conventions.
        """
        ...


# ---------------------------------------------------------------------------
# ACT/ACT ICMA  (ISMA Rule 251)
# ---------------------------------------------------------------------------

class ActActICMA:
    """ACT/ACT ICMA day-count fraction.

    Formula
    -------
    DCF = Actual days in [start, end) / (Actual days in reference coupon period
           × coupon frequency)

    The reference coupon period is [ref_start, ref_end).  Callers must supply
    ref_start and ref_end for this convention; they are the unadjusted coupon
    dates bracketing the sub-period.

    For a stub period that spans two reference periods the fraction is split
    into sub-fractions summed across both periods (ICMA's quasi-coupon
    approach), but that decomposition is handled by AccruedInterest and
    PricingCore, not here.  This class computes the fraction for a single
    reference period.
    """

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        if ref_start is None or ref_end is None:
            raise ValueError(
                "ACT/ACT ICMA requires ref_start and ref_end (the coupon period)."
            )
        actual_days = Decimal((end - start).days)
        period_days = Decimal((ref_end - ref_start).days)
        if period_days == 0:
            raise ValueError(
                f"Reference period has zero length: {ref_start} to {ref_end}."
            )
        return actual_days / period_days


# ---------------------------------------------------------------------------
# ACT/360
# ---------------------------------------------------------------------------

class Act360:
    """ACT/360: actual days divided by a fixed 360-day year."""

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        actual_days = Decimal((end - start).days)
        return actual_days / Decimal(360)


# ---------------------------------------------------------------------------
# ACT/365 Fixed
# ---------------------------------------------------------------------------

class Act365:
    """ACT/365 Fixed: actual days divided by a fixed 365-day year."""

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        actual_days = Decimal((end - start).days)
        return actual_days / Decimal(365)


# ---------------------------------------------------------------------------
# 30/360 US  (ISDA / Bond Basis)
# ---------------------------------------------------------------------------

class Thirty360US:
    """30/360 US (ISDA Bond Basis).

    Rules (ISDA 2006 Section 4.16(f))
    ----------------------------------
    Let D1, M1, Y1 = day, month, year of start.
    Let D2, M2, Y2 = day, month, year of end.

    1. If D1 = 31, set D1 = 30.
    2. If D2 = 31 AND D1 = 30, set D2 = 30.

    Days = 360*(Y2-Y1) + 30*(M2-M1) + (D2-D1)
    DCF  = Days / 360
    """

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        y1, m1, d1 = start.year, start.month, start.day
        y2, m2, d2 = end.year, end.month, end.day

        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30

        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(days) / Decimal(360)


# ---------------------------------------------------------------------------
# 30E/360  (Eurobond)
# ---------------------------------------------------------------------------

class Thirty360E:
    """30E/360 (Eurobond basis).

    Rules
    -----
    1. If D1 = 31, set D1 = 30.
    2. If D2 = 31, set D2 = 30 (unconditionally, unlike 30/360 US).

    Days = 360*(Y2-Y1) + 30*(M2-M1) + (D2-D1)
    DCF  = Days / 360
    """

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        y1, m1, d1 = start.year, start.month, start.day
        y2, m2, d2 = end.year, end.month, end.day

        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30

        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(days) / Decimal(360)


# ---------------------------------------------------------------------------
# Registry and public dispatch function
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, DayCountBase] = {
    "ACT/ACT ICMA": ActActICMA(),
    "ACT/360":       Act360(),
    "ACT/365":       Act365(),
    "30/360 US":     Thirty360US(),
    "30E/360":       Thirty360E(),
}


def day_count_fraction(
    convention: str,
    start: date,
    end: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> Decimal:
    """Compute the day-count fraction for *convention* over [start, end).

    Parameters
    ----------
    convention:
        Name of the day-count convention (must be in SUPPORTED_CONVENTIONS).
    start, end:
        Period start (inclusive) and end dates.
    ref_start, ref_end:
        Reference coupon period required by ACT/ACT ICMA.

    Returns
    -------
    Decimal
        The day-count fraction as an exact Decimal.

    Raises
    ------
    ValueError
        If *convention* is not recognised or *end* < *start*.
    """
    if end < start:
        raise ValueError(f"end ({end}) must be >= start ({start}).")
    calculator = _REGISTRY.get(convention)
    if calculator is None:
        supported = ", ".join(_REGISTRY)
        raise ValueError(
            f"Unknown day-count convention '{convention}'. "
            f"Supported: {supported}."
        )
    return calculator.fraction(start, end, ref_start, ref_end)


def supported_conventions() -> list[str]:
    """Return the list of recognised day-count convention names."""
    return list(_REGISTRY)
