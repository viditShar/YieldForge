"""PricingCore – the single discounting function for the entire engine.

Design notes
------------
* Every pricing-related output (dirty price, clean price, duration, convexity)
  is derived by calling this one function.  Nothing re-implements discounting.

ACT/ACT ICMA year fractions
----------------------------
Time from settlement to each future cash flow is accumulated period by period
(ISMA Rule 251):

  t(flow_0) = dcf_period_first / freq
            = (actual_days_to_first_future_coupon / period_days) / freq

  t(flow_k) = t(flow_0) + k / freq    for k = 1, 2, 3, …

where period_days is the length of the coupon period that contains settlement,
and freq is the bond's coupon frequency from BondSpec.

prev_coupon for the first period falls back to issue_date when settlement is
in the first coupon period (before any payment has been made).  Using
settlement itself as the fallback (the previous bug) would force dcf_first = 1
and make dirty price independent of how far into the first period we are.

For non-ICMA conventions the year fraction is computed directly from the
day-count formula applied to [settlement, payment_date].

Compounding
-----------
  Periodic:    DF(t) = 1 / (1 + y/m)^(m*t)
  Continuous:  DF(t) = exp(-y * t)
"""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from typing import Sequence

from yieldforge.conventions.day_count import day_count_fraction
from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext


# ---------------------------------------------------------------------------
# Discount factor helpers
# ---------------------------------------------------------------------------

def _discount_factor_flat(ytm: float, t: float, freq: int | None) -> float:
    if t <= 0.0:
        return 1.0
    if freq is None:
        return math.exp(-ytm * t)
    return (1.0 + ytm / freq) ** (-freq * t)


def _interpolate_spot(curve: tuple[tuple[float, Decimal], ...], t: float) -> float:
    if not curve:
        raise ValueError("Spot curve is empty.")
    tenors = [pair[0] for pair in curve]
    rates  = [float(pair[1]) for pair in curve]
    if t <= tenors[0]:
        return rates[0]
    if t >= tenors[-1]:
        return rates[-1]
    for i in range(len(tenors) - 1):
        if tenors[i] <= t <= tenors[i + 1]:
            slope = (rates[i + 1] - rates[i]) / (tenors[i + 1] - tenors[i])
            return rates[i] + slope * (t - tenors[i])
    return rates[-1]


# ---------------------------------------------------------------------------
# Year-fraction helper (non-ICMA)
# ---------------------------------------------------------------------------

def _year_fraction(
    settlement: date,
    payment_date: date,
    convention: str,
    prev_coupon_date: date | None,
    next_coupon_date: date | None,
) -> float:
    """Year fraction from settlement to payment_date for non-ICMA conventions."""
    dcf = day_count_fraction(
        convention=convention,
        start=settlement,
        end=payment_date,
        ref_start=prev_coupon_date,
        ref_end=next_coupon_date,
    )
    return float(dcf)


# ---------------------------------------------------------------------------
# ICMA time map
# ---------------------------------------------------------------------------

def _build_icma_time_map(
    flows: Sequence[CashFlow],
    settlement: date,
    freq: int,
    issue_date: date,
) -> dict[date, float]:
    """Pre-compute ICMA year fractions from settlement to each future flow.

    For ACT/ACT ICMA, time is accumulated period by period (ISMA Rule 251):

      t(flow_0) = dcf_period_first / freq
      t(flow_k) = t(flow_0) + k / freq    (k full periods after flow_0)

    dcf_period_first = actual_days / period_days  (a value in [0, 1]).

    Parameters
    ----------
    flows:
        Ordered cash-flow schedule.
    settlement:
        Pricing date.
    freq:
        Coupon frequency from BondSpec.  Never inferred from period lengths.
    issue_date:
        Bond issue date.  Used as prev_coupon when settlement falls before
        the first payment (i.e. in the first coupon period of a new issue).
    """
    all_dates = [cf.payment_date for cf in flows]

    # Last payment date on or before settlement.
    # Fall back to issue_date (not settlement) for new issues.
    prev_coupon: date = issue_date
    for d in all_dates:
        if d <= settlement:
            prev_coupon = d

    # First payment date strictly after settlement.
    next_coupon: date | None = None
    for d in all_dates:
        if d > settlement:
            next_coupon = d
            break

    if next_coupon is None:
        return {cf.payment_date: 0.0 for cf in flows}

    # Period fraction for the first (possibly partial) period: in [0, 1].
    actual_days = (next_coupon - settlement).days
    period_days = (next_coupon - prev_coupon).days
    dcf_period_first = actual_days / period_days if period_days > 0 else 0.0

    # Year fraction to first future flow.
    t_first = dcf_period_first / freq

    t_map: dict[date, float] = {}
    period_index = 0

    for d in all_dates:
        if d <= settlement:
            t_map[d] = 0.0
            continue
        if d == next_coupon:
            t_map[d] = t_first
            period_index = 1
        else:
            t_map[d] = t_first + period_index / freq
            period_index += 1

    return t_map


# ---------------------------------------------------------------------------
# Public pricing function
# ---------------------------------------------------------------------------

def dirty_price(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
) -> Decimal:
    """Compute the dirty (full) price as the present value of all cash flows.

    Parameters
    ----------
    flows:
        Ordered list of CashFlow objects from ScheduleBuilder.
    settlement:
        Pricing date (cash flows on or before settlement are excluded).
    context:
        ValuationContext carrying the yield or curve and compounding convention.
    bond_day_count:
        The effective day-count convention (may be overridden by context).
    coupon_brackets:
        Not needed for ICMA (time map is built automatically).  For other
        conventions, optionally supply (prev, next) unadjusted coupon dates
        per flow.
    coupon_frequency:
        Required for ACT/ACT ICMA.  Taken from BondSpec.coupon_frequency.
        Raises ValueError if None and convention is ICMA.
    issue_date:
        Required for ACT/ACT ICMA to handle the first coupon period correctly.
        Raises ValueError if None and convention is ICMA.

    Returns
    -------
    Decimal
        Dirty price in the same currency units as face value.
    """
    convention = context.day_count_override or bond_day_count
    freq = context.compounding_frequency

    if convention == "ACT/ACT ICMA":
        if coupon_frequency is None:
            raise ValueError(
                "dirty_price requires coupon_frequency for ACT/ACT ICMA. "
                "Pass spec.coupon_frequency."
            )
        if issue_date is None:
            raise ValueError(
                "dirty_price requires issue_date for ACT/ACT ICMA. "
                "Pass spec.issue_date."
            )
        time_map = _build_icma_time_map(flows, settlement, coupon_frequency, issue_date)
    else:
        time_map = {}

    pv = 0.0

    for idx, cf in enumerate(flows):
        if cf.payment_date <= settlement:
            continue

        if convention == "ACT/ACT ICMA":
            t = time_map[cf.payment_date]
        else:
            if coupon_brackets is not None:
                prev_c, next_c = coupon_brackets[idx]
            else:
                prev_c = next_c = None
            t = _year_fraction(settlement, cf.payment_date, convention, prev_c, next_c)

        if context.is_flat_yield:
            ytm = float(context.yield_value)  # type: ignore[arg-type]
            df = _discount_factor_flat(ytm, t, freq)
        else:
            assert context.curve is not None
            s = _interpolate_spot(context.curve, t)
            df = _discount_factor_flat(s, t, freq)

        pv += float(cf.total_amount) * df

    return Decimal(str(round(pv, 10)))
