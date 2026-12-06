"""ScheduleBuilder – generates the ordered cash-flow schedule for a bond.

Design notes
------------
* Coupon dates are generated backward from maturity (ICMA convention).
  This naturally places any stub at the front.
* Stub detection covers three cases:
    1. Explicit short first coupon: first_coupon_date supplied and falls
       between (prev_regular, next_regular) — shorter than one full period.
    2. Explicit long first coupon: first_coupon_date supplied and falls
       before prev_regular — longer than one full period.
    3. Implicit stub: no first_coupon_date, but issue_date does not fall
       on the back-generated grid.  The first back-generated date acts as
       the first coupon; accrual starts from issue_date, not from the
       previous regular date.
* For case 3 the coupon amount is a full coupon (the first coupon pays a
  full period to the first grid date regardless of issue date), but the
  accrual period for the first coupon starts from issue_date.  This is
  the standard market treatment for most bond types.
* CashFlow amounts use Decimal arithmetic throughout to preserve exactness.

Public functions
----------------
build_schedule(spec)         → list[CashFlow]
prev_next_coupon(spec, d)    → CouponBracket
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import NamedTuple

from dateutil.relativedelta import relativedelta

from yieldforge.conventions.calendar import adjust
from yieldforge.conventions.day_count import day_count_fraction
from yieldforge.models.bond import BondSpec
from yieldforge.models.cashflow import CashFlow


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _add_months(d: date, months: int) -> date:
    """Add an integer number of months to *d*, clamping to month-end."""
    return (d + relativedelta(months=months)).replace()


def _generate_raw_dates(spec: BondSpec) -> list[date]:
    """Generate unadjusted coupon dates by stepping back from maturity.

    Returns a sorted list of unadjusted dates: first coupon → maturity.
    When first_coupon_date is supplied it replaces the first back-generated
    date; the remaining regular dates are unchanged.

    For a long first coupon (first_coupon_date > one full period after
    issue), the back-generation naturally stops at the right place because
    the loop terminates when d < first_coupon_date.
    """
    period_months = spec.coupon_period_months
    dates: list[date] = [spec.maturity_date]
    d = spec.maturity_date

    if spec.first_coupon_date is not None:
        # Back-generate until we pass the explicit first coupon date.
        while True:
            d = _add_months(d, -period_months)
            if d < spec.first_coupon_date:
                break
            # Only append if this date is strictly after first_coupon_date
            # (avoids a duplicate when back-generation lands exactly on it).
            if d > spec.first_coupon_date:
                dates.append(d)
        # The explicit first coupon date heads the schedule.
        dates.append(spec.first_coupon_date)
    else:
        # Back-generate until we reach or pass issue_date.
        while True:
            d = _add_months(d, -period_months)
            if d <= spec.issue_date:
                break
            dates.append(d)
        # If the last back-generated date did not land exactly on issue_date,
        # the first entry in the sorted list is the first regular coupon date
        # (which may be on the grid regardless of issue_date).  No explicit
        # stub date is prepended; the schedule starts at the first grid date.

    dates.sort()
    return dates


def _stub_coupon_amount(
    spec: BondSpec,
    stub_start: date,
    stub_end: date,
    ref_start: date,
    ref_end: date,
) -> Decimal:
    """Coupon amount for a stub period using the quasi-coupon DCF (ICMA 251).

    stub_coupon = face × (coupon_rate / freq) × DCF(stub) / DCF(full_period)

    For ACT/ACT ICMA both DCF calls return year fractions
    (actual / (period_days × freq)), so the ratio eliminates the freq factor
    and gives the correct period-fraction scaling.  For fixed-denominator
    conventions the ratio of two year fractions gives the same result.
    """
    dcf_stub = day_count_fraction(
        spec.day_count, stub_start, stub_end,
        ref_start=ref_start, ref_end=ref_end,
        freq=spec.coupon_frequency,
    )
    dcf_full = day_count_fraction(
        spec.day_count, ref_start, ref_end,
        ref_start=ref_start, ref_end=ref_end,
        freq=spec.coupon_frequency,
    )
    if dcf_full == Decimal(0):
        raise ValueError("Full coupon period has zero length.")
    return (
        spec.face_value
        * spec.coupon_rate
        / Decimal(spec.coupon_frequency)
        * dcf_stub
        / dcf_full
    ).quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP)


def _is_explicit_stub(spec: BondSpec, raw_dates: list[date]) -> bool:
    """Return True if first_coupon_date creates a stub vs. the grid.

    A stub exists when the first_coupon_date is explicitly set AND the
    period from issue_date to first_coupon_date is not exactly one full
    coupon period (allowing ±1 day for month-end clamping).
    """
    if spec.first_coupon_date is None:
        return False
    if len(raw_dates) < 1:
        return False
    # The regular date one full period before first_coupon_date.
    prev_regular = _add_months(raw_dates[0], -spec.coupon_period_months)
    # It is a stub if issue_date is NOT on (or within 1 day of) prev_regular.
    return abs((spec.issue_date - prev_regular).days) > 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_schedule(spec: BondSpec) -> list[CashFlow]:
    """Build the complete cash-flow schedule for *spec*.

    Returns
    -------
    list[CashFlow]
        Sorted by payment_date ascending.  The final entry carries the full
        principal (bullet redemption) in addition to its coupon.

    Raises
    ------
    ValueError
        If the schedule cannot be constructed from the given BondSpec.
    """
    raw_dates = _generate_raw_dates(spec)

    if len(raw_dates) < 1:
        raise ValueError(
            "Could not generate any coupon dates for the given BondSpec."
        )

    # Adjust all dates to business days.
    adjusted = [
        adjust(d, spec.business_day_convention, spec.calendar)
        for d in raw_dates
    ]

    # Regular periodic coupon amount (full period).
    full_coupon = (
        spec.face_value
        * spec.coupon_rate
        / Decimal(spec.coupon_frequency)
    ).quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP)

    is_stub = _is_explicit_stub(spec, raw_dates)

    flows: list[CashFlow] = []

    for i, pay_date in enumerate(adjusted):
        is_first = (i == 0)
        is_last  = (i == len(adjusted) - 1)

        principal = spec.face_value if is_last else Decimal(0)

        if is_first and is_stub and len(raw_dates) >= 1:
            # Explicit stub: scale coupon by actual stub fraction.
            # ref period = [prev_regular, first_coupon_date]
            prev_regular = _add_months(raw_dates[0], -spec.coupon_period_months)
            coupon = _stub_coupon_amount(
                spec,
                stub_start=spec.issue_date,
                stub_end=raw_dates[0],       # = first_coupon_date
                ref_start=prev_regular,
                ref_end=raw_dates[0],
            )
        else:
            coupon = full_coupon

        flows.append(CashFlow(
            payment_date=pay_date,
            coupon_amount=coupon,
            principal_amount=principal,
        ))

    return flows


# ---------------------------------------------------------------------------
# Coupon bracket lookup
# ---------------------------------------------------------------------------

class CouponBracket(NamedTuple):
    """The coupon period surrounding a given settlement date."""
    prev_coupon: date            # Adjusted last coupon date on or before settlement.
    next_coupon: date            # Adjusted first coupon date strictly after settlement.
    prev_coupon_unadj: date      # Unadjusted previous coupon (for DCF reference).
    next_coupon_unadj: date      # Unadjusted next coupon (for DCF reference).


def prev_next_coupon(spec: BondSpec, settlement: date) -> CouponBracket:
    """Return the coupon bracket surrounding *settlement*.

    Special cases
    -------------
    * Settlement on a coupon date: prev == settlement, next = following coupon.
    * Settlement on the maturity date: prev = last coupon, next = maturity.

    Raises
    ------
    ValueError
        If settlement is outside [issue_date, maturity_date].
    """
    if settlement < spec.issue_date or settlement > spec.maturity_date:
        raise ValueError(
            f"settlement ({settlement}) is outside the bond's life "
            f"[{spec.issue_date}, {spec.maturity_date}]."
        )

    raw_dates = _generate_raw_dates(spec)
    # Prepend issue_date as the synthetic period-0 reference.
    unadj_all = [spec.issue_date] + raw_dates
    adj_all = [spec.issue_date] + [
        adjust(d, spec.business_day_convention, spec.calendar)
        for d in raw_dates
    ]

    # Find the first adjusted date strictly after settlement.
    for i, adj_date in enumerate(adj_all):
        if adj_date > settlement:
            prev_idx = max(0, i - 1)
            return CouponBracket(
                prev_coupon=adj_all[prev_idx],
                next_coupon=adj_all[i],
                prev_coupon_unadj=unadj_all[prev_idx],
                next_coupon_unadj=unadj_all[i],
            )

    # Settlement is on the maturity date.
    last_idx = len(adj_all) - 1
    return CouponBracket(
        prev_coupon=adj_all[last_idx - 1],
        next_coupon=adj_all[last_idx],
        prev_coupon_unadj=unadj_all[last_idx - 1],
        next_coupon_unadj=unadj_all[last_idx],
    )
