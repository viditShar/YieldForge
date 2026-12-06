"""PricingCore – the single discounting function for the entire engine.

Design notes
------------
* Every pricing-related output (dirty price, clean price, duration, convexity)
  is derived by calling this one function.  Nothing re-implements discounting.
* The function signature is deliberately simple:
      dirty_price(flows, settlement, context, bond_day_count) → Decimal
* Two discount modes:
    1. Flat yield (periodic or continuous compounding).
    2. Spot-rate curve (linear interpolation between supplied tenors).

ACT/ACT ICMA year fractions
----------------------------
For ACT/ACT ICMA, the year fraction from settlement to a distant payment must
be accumulated period by period (ICMA Rule 251).  Computing a single fraction
from settlement to a distant date using an intermediate reference period gives
wrong results when leap years are involved.

We therefore compute year fractions as follows:
  1. The first (possibly partial) period: DCF(settlement, next_coupon) where
     ref = [last_coupon_on_or_before_settlement, next_coupon].
  2. Each subsequent full period: 1.0 (by definition of ACT/ACT ICMA —
     a full coupon period always contributes exactly 1/frequency years, and
     here we express t in years already, so each full period = 1.0).
  3. The year fraction to payment N periods away = t_first + (N-1).

For non-ICMA conventions the year fraction is computed directly from the
day-count formula applied to [settlement, payment_date].

Compounding convention
----------------------
  Periodic:    DF(t) = 1 / (1 + y/m)^(m*t)   where m = compounding_frequency
  Continuous:  DF(t) = exp(-y * t)
  If compounding_frequency is None → continuous.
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
    """Return the discount factor for time *t* years at flat yield *ytm*."""
    if t <= 0.0:
        return 1.0
    if freq is None:
        return math.exp(-ytm * t)
    return (1.0 + ytm / freq) ** (-freq * t)


def _interpolate_spot(curve: tuple[tuple[float, Decimal], ...], t: float) -> float:
    """Linear interpolation of a spot-rate curve at tenor *t*."""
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
# Year-fraction helpers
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


def _build_icma_time_map(
    flows: Sequence[CashFlow],
    settlement: date,
) -> dict[date, float]:
    """Pre-compute ICMA year fractions from settlement to each future flow.

    For ACT/ACT ICMA, time is accumulated period by period:
      t(flow_0) = DCF(settlement, next_coupon, ref=[prev_coupon, next_coupon])
      t(flow_k) = t(flow_0) + k      for k = 1, 2, 3, ...

    where the first next_coupon is the first payment date strictly after
    settlement, and prev_coupon is the last payment date on or before
    settlement.

    Each subsequent full period contributes exactly 1.0 to t (by ICMA
    definition: one full coupon period = one period unit = 1/freq years,
    but here t is in period-units for the discount formula
    DF = (1 + y/m)^(-m*t) with freq=m — so a full period contributes 1/freq
    to t in years).

    Wait — the standard periodic discount formula uses t in YEARS:
      DF = (1 + y/m)^(-m * t_years)
    So for a full semi-annual period: t_years = 0.5, and DF = (1 + y/2)^-1.

    For ICMA: each full period contributes 1/m years to t_years.
    The first partial period contributes dcf_first / m years, where
    dcf_first = actual_days / period_days (the ICMA fraction within [0,1]).

    Therefore:
      t(flow_0) = dcf_first / freq     (year fraction of the first period)
      t(flow_k) = t(flow_0) + k/freq   (k full periods after flow_0)
    """
    all_dates = [cf.payment_date for cf in flows]

    # Last payment date on or before settlement.
    prev_coupon: date = settlement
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
        # All flows are on or before settlement (bond has matured).
        return {cf.payment_date: 0.0 for cf in flows}

    # ICMA fraction for the first partial period.
    actual_days  = (next_coupon - settlement).days
    period_days  = (next_coupon - prev_coupon).days
    if period_days == 0:
        dcf_first = 0.0
    else:
        dcf_first = actual_days / period_days

    # Coupon frequency: the number of coupon periods per year.  Infer it
    # from the period length.  12 months / period_months ≈ freq.
    # For annual bonds: period ≈ 365 days → freq = 1.
    # For semi-annual: period ≈ 182 days → freq = 2.
    # We approximate by counting future flows per year from the schedule.
    # Simpler: freq = round(365 / period_days) but capped at reasonable values.
    freq_approx = max(1, round(365.0 / period_days)) if period_days > 0 else 1

    t_map: dict[date, float] = {}
    period_index = 0

    for d in all_dates:
        if d <= settlement:
            t_map[d] = 0.0
            continue
        if d == next_coupon:
            t_map[d] = dcf_first / freq_approx
            period_index = 1
        else:
            t_map[d] = (dcf_first + period_index) / freq_approx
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
        For non-ICMA conventions: not needed; pass None.
        For ACT/ACT ICMA: not needed either — time fractions are built
        automatically using the period-accumulation method.

    Returns
    -------
    Decimal
        Dirty price in the same currency units as the face value in *flows*.
    """
    convention = context.day_count_override or bond_day_count
    freq = context.compounding_frequency

    # Pre-compute year fractions for all flows.
    if convention == "ACT/ACT ICMA":
        time_map = _build_icma_time_map(flows, settlement)
    else:
        time_map = {}   # Computed inline for other conventions.

    pv = 0.0

    for idx, cf in enumerate(flows):
        if cf.payment_date <= settlement:
            continue  # Already paid.

        # --- Year fraction ---
        if convention == "ACT/ACT ICMA":
            t = time_map[cf.payment_date]
        else:
            # Non-ICMA: compute directly (no ref periods needed).
            if coupon_brackets is not None:
                prev_c, next_c = coupon_brackets[idx]
            else:
                prev_c = next_c = None
            t = _year_fraction(settlement, cf.payment_date, convention, prev_c, next_c)

        # --- Discount factor ---
        if context.is_flat_yield:
            ytm = float(context.yield_value)  # type: ignore[arg-type]
            df = _discount_factor_flat(ytm, t, freq)
        else:
            assert context.curve is not None
            s = _interpolate_spot(context.curve, t)
            df = _discount_factor_flat(s, t, freq)

        pv += float(cf.total_amount) * df

    return Decimal(str(round(pv, 10)))
