"""Day-count fraction calculators.

Design notes
------------
* Strategy pattern: each convention is a separate class implementing the
  DayCountBase protocol.  Adding a new convention is adding one class;
  no existing code is touched.
* All methods return a year fraction — the fraction of a calendar year
  represented by the period [start, end).  This contract is uniform across
  all conventions; callers should never need to rescale by frequency.
* ACT/ACT ICMA: DCF = actual_days / (period_days × freq).
  The caller supplies ref_start, ref_end (the full coupon period) and freq
  (coupons per year).  Without freq the formula would return a period
  fraction rather than a year fraction, overstating accrued interest by a
  factor of freq.
* The public entry point is day_count_fraction(...) which dispatches to the
  right class.  Callers never instantiate calculators directly.

Conventions implemented
-----------------------
ACT/ACT ICMA  – ISMA Rule 251, used for most government bonds.
ACT/360       – used for money-market instruments and some corps.
ACT/365       – fixed 365-day year, common in GBP markets.
30/360 US     – ISDA 30/360, used for US corporate and muni bonds.
30E/360       – Eurobond (30E/360), used for EUR corporate bonds.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Protocol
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
        freq: int | None = None,
    ) -> Decimal:
        """Return the year fraction for the period [start, end).

        Parameters
        ----------
        start:
            Period start date (inclusive).
        end:
            Period end date.
        ref_start, ref_end:
            Reference coupon period.  Required by ACT/ACT ICMA; ignored by
            fixed-denominator conventions.
        freq:
            Coupon frequency (payments per year).  Required by ACT/ACT ICMA
            to convert the period fraction to a year fraction.  Ignored by
            other conventions.
        """
        ...


# ---------------------------------------------------------------------------
# ACT/ACT ICMA  (ISMA Rule 251)
# ---------------------------------------------------------------------------

class ActActICMA:
    """ACT/ACT ICMA year fraction.

    Formula
    -------
    DCF = actual_days / (period_days × freq)

    where period_days = (ref_end − ref_start).days and freq is the number
    of coupon payments per year.

    This returns a true year fraction.  For a 182-day semi-annual period
    with 91 days elapsed, DCF = 91 / (182 × 2) = 0.25, giving accrued
    interest = face × annual_rate × 0.25 = one quarter of the annual coupon.
    """

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        freq: int | None = None,
    ) -> Decimal:
        if ref_start is None or ref_end is None:
            raise ValueError(
                "ACT/ACT ICMA requires ref_start and ref_end (the coupon period)."
            )
        if freq is None:
            raise ValueError(
                "ACT/ACT ICMA requires freq (coupon frequency) to produce a "
                "year fraction.  Pass freq=1 for annual, freq=2 for semi-annual, etc."
            )
        actual_days = Decimal((end - start).days)
        period_days = Decimal((ref_end - ref_start).days)
        if period_days == 0:
            raise ValueError(
                f"Reference period has zero length: {ref_start} to {ref_end}."
            )
        return actual_days / (period_days * Decimal(freq))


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
        freq: int | None = None,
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
        freq: int | None = None,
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
        freq: int | None = None,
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
        freq: int | None = None,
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
# Registry and public dispatch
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
    freq: int | None = None,
) -> Decimal:
    """Compute the year fraction for *convention* over [start, end).

    Parameters
    ----------
    convention:
        Name of the day-count convention.
    start, end:
        Period start (inclusive) and end dates.
    ref_start, ref_end:
        Reference coupon period.  Required for ACT/ACT ICMA.
    freq:
        Coupon frequency.  Required for ACT/ACT ICMA to yield a year fraction.

    Returns
    -------
    Decimal
        Year fraction as an exact Decimal.

    Raises
    ------
    ValueError
        If the convention is not recognised, end < start, or required
        arguments are missing for ACT/ACT ICMA.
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
    return calculator.fraction(start, end, ref_start, ref_end, freq)


def supported_conventions() -> list[str]:
    """Return the list of recognised day-count convention names."""
    return list(_REGISTRY)
