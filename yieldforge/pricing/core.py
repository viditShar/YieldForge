"""PricingCore – the single discounting function for the entire engine.

Every pricing-related output is derived by calling this one function.

ICMA year fractions (ISMA Rule 251)
----------------------------------
Time from settlement to each future cash flow is accumulated period by period.

For a settlement inside the FIRST coupon period, the reference period is
the regular grid period, not the stub:

  Short stub (issue after regular_prev):
    dcf_period_first = (first_coupon − settlement) / (first_coupon − regular_prev)

  Long stub (issue before regular_prev, spans two reference periods):
    piece A: [settlement, regular_prev]  ref = [regular_prev − 6m, regular_prev]
    piece B: full
    dcf_period_first = days_A / ref_A_days + 1

  t_first = dcf_period_first / freq
  t(flow_k) = t_first + k / freq

The regular reference period is passed in as first_ref_period=(regular_prev,
first_coupon) by callers that know the schedule (the api.price facade
derives it via schedule.stub_ref_period).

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

from dateutil.relativedelta import relativedelta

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

def _icma_first_period_fraction(
    settlement: date,
    first_ref_period: tuple[date, date],
    period_months: int,
) -> float:
    """Period fraction (in [0, 2]) from settlement to first coupon.

    first_ref_period = (regular_prev, first_coupon).  Splits a long stub
    across two reference periods per ICMA Rule 251 §4.
    """
    regular_prev, first_coupon = first_ref_period

    ref_b_days = (first_coupon - regular_prev).days
    ref_a_start = regular_prev + relativedelta(months=-period_months)
    ref_a_days = (regular_prev - ref_a_start).days

    if settlement >= regular_prev:
        # In the final piece: [settlement, first_coupon] / ref B.
        days = (first_coupon - settlement).days
        return days / ref_b_days if ref_b_days else 0.0
    else:
        # In piece A + full piece B.
        days_a = (regular_prev - settlement).days
        return days_a / ref_a_days + 1.0 if ref_a_days else 0.0


def _build_icma_time_map(
    flows: Sequence[CashFlow],
    settlement: date,
    freq: int,
    issue_date: date,
    first_ref_period: tuple[date, date] | None = None,
) -> dict[date, float]:
    """Pre-compute ICMA year fractions from settlement to each future flow.

    Parameters
    ----------
    freq:
        Coupon frequency from BondSpec.  Never inferred.
    issue_date:
        Fallback prev_coupon when no past flow exists (first period).
    first_ref_period:
        (regular_prev, first_coupon) for stub bonds, from
        schedule.stub_ref_period.  When given and settlement is in the
        first coupon period, the fraction is computed against the regular
        reference period (short stub) or split across two pieces (long stub).
    """
    all_dates = [cf.payment_date for cf in flows]

    # Last payment date on or before settlement; fallback issue_date.
    prev_coupon: date = issue_date
    for d in all_dates:
        if d <= settlement:
            prev_coupon = d

    next_coupon: date | None = None
    for d in all_dates:
        if d > settlement:
            next_coupon = d
            break

    if next_coupon is None:
        return {cf.payment_date: 0.0 for cf in flows}

    # --- First-period fraction ---
    if (
        first_ref_period is not None
        and prev_coupon == issue_date
        and abs((issue_date - first_ref_period[0]).days) > 1
    ):
        # Explicit stub: use the regular reference period.
        period_months = 12 // freq
        dcf_period_first = _icma_first_period_fraction(
            settlement, first_ref_period, period_months
        )
    else:
        # Regular first period: [prev_coupon, next_coupon] is a regular grid period.
        period_days = (next_coupon - prev_coupon).days
        actual_days = (next_coupon - settlement).days
        dcf_period_first = actual_days / period_days if period_days > 0 else 0.0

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
    first_ref_period: tuple[date, date] | None = None,
) -> Decimal:
    """Compute the dirty (full) price as the present value of all cash flows.

    Parameters
    ----------
    coupon_frequency, issue_date, first_ref_period:
        Required for ACT/ACT ICMA.  Prefer the api.price facade, which
        derives all of them from the BondSpec.
    """
    convention = context.day_count_override or bond_day_count
    freq = context.compounding_frequency

    if convention == "ACT/ACT ICMA":
        if coupon_frequency is None or issue_date is None:
            raise ValueError(
                "dirty_price requires coupon_frequency and issue_date for "
                "ACT/ACT ICMA.  Use yieldforge.api.price to avoid wiring them by hand."
            )
        time_map = _build_icma_time_map(
            flows, settlement, coupon_frequency, issue_date, first_ref_period
        )
    else:
        time_map = {}

    pv = 0.0

    for idx, cf in enumerate(flows):
        if cf.payment_date <= settlement:
            continue

        if convention == "ACT/ACT ICMA":
            t = time_map[cf.payment_date]
        else:
            prev_c, next_c = (coupon_brackets[idx] if coupon_brackets else (None, None))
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
