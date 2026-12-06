"""ScheduleBuilder – generates the ordered cash-flow schedule for a bond.

Design notes
------------
* Coupon dates are generated backward from maturity (ICMA convention).
  This naturally places any stub at the front.

ICMA reference periods
----------------------
For ACT/ACT ICMA, every period fraction is computed as:

    actual_days / (reference_period_days × freq)

The *reference period* is always the regular coupon period on the grid,
NOT the stub period itself.  For a short first stub:

    Issue 2020-03-01, first coupon 2020-07-15, regular grid: Jan 15 / Jul 15
    Reference period = [2020-01-15, 2020-07-15]  (182 days)
    Accrual from issue: actual = (settlement − 2020-03-01).days
    DCF = actual / (182 × 2)

This is ICMA Rule 251 §4(c).  Using the stub period itself as the reference
(as was done previously) gives wrong fractions and prices.

For a long first stub:

    Issue 2020-01-01, first coupon 2020-09-15, grid: Mar 15 / Sep 15
    The long stub spans two reference periods:
      Period A: [2020-01-01, 2020-03-15]  ref = [2019-09-15, 2020-03-15]
      Period B: [2020-03-15, 2020-09-15]  ref = [2020-03-15, 2020-09-15]
    t_first = days_A/(ref_A_days×freq) + days_B/(ref_B_days×freq)

This module exposes the reference period via CouponBracket so that
accrued.py and pricing/core.py use the same source of truth.

Public functions
----------------
build_schedule(spec)         → list[CashFlow]
prev_next_coupon(spec, d)    → CouponBracket
stub_ref_period(spec)        → (ref_start, ref_end) | None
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

    Returns a sorted list: first coupon → maturity.
    """
    period_months = spec.coupon_period_months
    dates: list[date] = [spec.maturity_date]
    d = spec.maturity_date

    if spec.first_coupon_date is not None:
        while True:
            d = _add_months(d, -period_months)
            if d < spec.first_coupon_date:
                break
            if d > spec.first_coupon_date:
                dates.append(d)
        dates.append(spec.first_coupon_date)
    else:
        while True:
            d = _add_months(d, -period_months)
            if d <= spec.issue_date:
                break
            dates.append(d)

    dates.sort()
    return dates


def stub_ref_period(spec: BondSpec) -> tuple[date, date] | None:
    """Return the ICMA reference period for the first coupon, or None.

    For a regular bond (issue on grid) this returns None.
    For a stub bond this returns (regular_prev, first_coupon_date) where
    regular_prev = first_coupon_date − coupon_period_months.

    This is the period used for ICMA day-count fractions in the stub,
    per ICMA Rule 251 §4(c).  It is NOT the stub period itself.
    """
    if spec.first_coupon_date is None:
        return None
    raw = _generate_raw_dates(spec)
    first_coupon = raw[0]   # = spec.first_coupon_date
    regular_prev = _add_months(first_coupon, -spec.coupon_period_months)
    # Only a stub if issue_date ≠ regular_prev.
    if abs((spec.issue_date - regular_prev).days) <= 1:
        return None
    return (regular_prev, first_coupon)


def first_stub_accrual_year_fraction(spec: BondSpec, settlement: date) -> Decimal:
    """Year fraction of accrued interest in the first (stub) period.

    Accrual runs from issue_date.  Uses _stub_elapsed_periods (the same
    two-piece decomposition as the stub coupon), divided by the coupon
    frequency to give a year fraction.
    """
    periods = _stub_elapsed_periods(spec, settlement)
    return Decimal(str(periods)) / Decimal(spec.coupon_frequency)


def _stub_elapsed_periods(spec: BondSpec, end_date: date) -> float:
    """Coupon periods elapsed from issue_date to end_date in the first period.

    Uses the ICMA two-piece decomposition for long stubs:
      piece A: [issue, regular_prev]  / ref_A_days
      piece B: [max(issue, regular_prev), end] / ref_B_days

    For short stubs (issue after regular_prev) only piece B applies.
    For a regular bond (no stub) the plain grid fraction is used.
    """
    ref = stub_ref_period(spec)
    period_months = spec.coupon_period_months

    if ref is None:
        # No stub: measure against the regular grid period.
        raw = _generate_raw_dates(spec)
        first_coupon = raw[0]
        prev = _add_months(first_coupon, -period_months)
        pdays = (first_coupon - prev).days
        return (end_date - spec.issue_date).days / pdays if pdays else 0.0

    regular_prev, first_coupon = ref
    ref_b_days = (first_coupon - regular_prev).days
    ref_a_start = regular_prev + relativedelta(months=-period_months)
    ref_a_days = (regular_prev - ref_a_start).days

    piece_a = 0.0
    if spec.issue_date < regular_prev and end_date > spec.issue_date:
        a_end = min(end_date, regular_prev)
        piece_a = (a_end - spec.issue_date).days / ref_a_days if ref_a_days else 0.0

    piece_b = 0.0
    b_start = max(spec.issue_date, regular_prev)
    if end_date > b_start:
        piece_b = (end_date - b_start).days / ref_b_days if ref_b_days else 0.0

    return piece_a + piece_b


def _stub_coupon_amount(
    spec: BondSpec,
    stub_start: date,
    stub_end: date,
    ref_start: date,
    ref_end: date,
) -> Decimal:
    """Coupon for a stub using the ICMA quasi-coupon decomposition.

    stub_coupon = face × (rate / freq) × periods_elapsed(issue → first_coupon)

    where periods_elapsed uses the two-piece reference-period split for long
    stubs and the regular reference period for short stubs (see
    _stub_elapsed_periods).  stub_start / ref_start / ref_end are kept for
    non-ICMA conventions, which use the plain DCF ratio.
    """
    if spec.day_count == "ACT/ACT ICMA":
        periods = _stub_elapsed_periods(spec, stub_end)
        amount = spec.face_value * spec.coupon_rate / Decimal(spec.coupon_frequency) * Decimal(str(periods))
    else:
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
        amount = (
            spec.face_value * spec.coupon_rate / Decimal(spec.coupon_frequency)
            * dcf_stub / dcf_full
        )
    return amount.quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP)


def _is_explicit_stub(spec: BondSpec, raw_dates: list[date]) -> bool:
    """True if first_coupon_date creates a stub vs. the regular grid."""
    if spec.first_coupon_date is None:
        return False
    if len(raw_dates) < 1:
        return False
    prev_regular = _add_months(raw_dates[0], -spec.coupon_period_months)
    return abs((spec.issue_date - prev_regular).days) > 1


# ---------------------------------------------------------------------------
# Public: build_schedule
# ---------------------------------------------------------------------------

def build_schedule(spec: BondSpec) -> list[CashFlow]:
    """Build the complete cash-flow schedule for *spec*.

    Returns
    -------
    list[CashFlow]
        Sorted by payment_date ascending.

    Raises
    ------
    ValueError
        If the schedule cannot be constructed.
    """
    raw_dates = _generate_raw_dates(spec)

    if len(raw_dates) < 1:
        raise ValueError("Could not generate any coupon dates for the given BondSpec.")

    # Reject implicit stubs at the source: an off-grid issue date without
    # an explicit first_coupon_date would silently pay a full first coupon
    # for a short period.  The validator reports this as a structured error;
    # here it is a hard failure for direct schedule callers.
    if spec.first_coupon_date is None and raw_dates:
        prev_regular = _add_months(raw_dates[0], -spec.coupon_period_months)
        if abs((spec.issue_date - prev_regular).days) > 1:
            raise ValueError(
                f"issue_date ({spec.issue_date}) does not fall on the regular "
                f"coupon grid (expected {prev_regular}). An implicit stub period "
                "requires an explicit first_coupon_date so the first coupon is "
                "prorated correctly. See validator error "
                "IMPLICIT_STUB_REQUIRES_FIRST_COUPON_DATE."
            )

    adjusted = [adjust(d, spec.business_day_convention, spec.calendar) for d in raw_dates]

    full_coupon = (
        spec.face_value * spec.coupon_rate / Decimal(spec.coupon_frequency)
    ).quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP)

    is_stub = _is_explicit_stub(spec, raw_dates)

    flows: list[CashFlow] = []

    for i, pay_date in enumerate(adjusted):
        is_first = (i == 0)
        is_last  = (i == len(adjusted) - 1)
        principal = spec.face_value if is_last else Decimal(0)

        if is_first and is_stub:
            # Use the REGULAR reference period for the ICMA quasi-coupon fraction.
            regular_prev = _add_months(raw_dates[0], -spec.coupon_period_months)
            coupon = _stub_coupon_amount(
                spec,
                stub_start=spec.issue_date,
                stub_end=raw_dates[0],
                ref_start=regular_prev,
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
# Public: CouponBracket and prev_next_coupon
# ---------------------------------------------------------------------------

class CouponBracket(NamedTuple):
    """The coupon period surrounding a given settlement date.

    Attributes
    ----------
    prev_coupon, next_coupon:
        Adjusted dates bracketing settlement.
    prev_coupon_unadj, next_coupon_unadj:
        Unadjusted equivalents used as ICMA reference period start/end.
    icma_ref_start, icma_ref_end:
        The REGULAR ICMA reference period for this bracket.  For regular
        periods these equal prev_coupon_unadj / next_coupon_unadj.  For the
        first stub period, icma_ref_start is the regular grid date one
        period before next_coupon_unadj — NOT issue_date.
    """
    prev_coupon: date
    next_coupon: date
    prev_coupon_unadj: date
    next_coupon_unadj: date
    icma_ref_start: date
    icma_ref_end: date


def prev_next_coupon(spec: BondSpec, settlement: date) -> CouponBracket:
    """Return the coupon bracket surrounding *settlement*.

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
    unadj_all = [spec.issue_date] + raw_dates
    adj_all   = [spec.issue_date] + [
        adjust(d, spec.business_day_convention, spec.calendar) for d in raw_dates
    ]

    # For stub bonds, pre-compute the regular reference period for the first
    # coupon period (from issue_date up to first_coupon_date).
    _stub_ref = stub_ref_period(spec)

    for i, adj_date in enumerate(adj_all):
        if adj_date > settlement:
            prev_idx = max(0, i - 1)
            prev_unadj = unadj_all[prev_idx]
            next_unadj = unadj_all[i]

            # ICMA reference period: use the regular grid period.
            # For the first stub period (prev_unadj == issue_date), the ref
            # period is [regular_prev, first_coupon] not [issue_date, first_coupon].
            if _stub_ref is not None and prev_unadj == spec.issue_date:
                icma_ref_start, icma_ref_end = _stub_ref
            else:
                icma_ref_start = prev_unadj
                icma_ref_end   = next_unadj

            return CouponBracket(
                prev_coupon=adj_all[prev_idx],
                next_coupon=adj_all[i],
                prev_coupon_unadj=prev_unadj,
                next_coupon_unadj=next_unadj,
                icma_ref_start=icma_ref_start,
                icma_ref_end=icma_ref_end,
            )

    # Settlement on maturity date.
    last_idx = len(adj_all) - 1
    return CouponBracket(
        prev_coupon=adj_all[last_idx - 1],
        next_coupon=adj_all[last_idx],
        prev_coupon_unadj=unadj_all[last_idx - 1],
        next_coupon_unadj=unadj_all[last_idx],
        icma_ref_start=unadj_all[last_idx - 1],
        icma_ref_end=unadj_all[last_idx],
    )
