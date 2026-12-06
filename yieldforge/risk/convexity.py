"""Convexity and second-order price approximation.

Design notes
------------
* Convexity is computed analytically from the same cash-flow time fractions
  used in PricingCore.  It is NOT a bump-and-reprice by default.
* The finite-difference convexity (bump_convexity) is provided for test
  cross-checks only.
* Price approximation:
      ΔP ≈ −ModDur × P × Δy + ½ × Convexity × P × Δy²

Convexity formula (periodic compounding)
-----------------------------------------
  C = Σ [ t_i × (t_i + 1/m) × PV(CF_i) ] / (Dirty_Price × (1 + y/m)²)

  where m = compounding_frequency, t_i = year fraction to cash flow i.

Continuous compounding
-----------------------
  C = Σ [ t_i² × PV(CF_i) ] / Dirty_Price
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price, _discount_factor_flat, _year_fraction


@dataclass(frozen=True, slots=True)
class ConvexityResult:
    """Container for convexity analytics."""
    convexity: Decimal              # Annualised convexity (dimensionless).
    dollar_convexity: Decimal       # Convexity × DirtyPrice.


def compute_convexity(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
) -> ConvexityResult:
    """Compute annualised convexity analytically.

    Parameters
    ----------
    flows:
        Cash-flow schedule.
    settlement:
        Settlement date.
    context:
        Must have yield_value set.
    bond_day_count:
        Bond's day-count convention.
    coupon_brackets:
        Required for ACT/ACT ICMA.

    Returns
    -------
    ConvexityResult
    """
    if not context.is_flat_yield:
        raise ValueError("Convexity requires a flat yield (yield_value) context.")

    ytm = float(context.yield_value)  # type: ignore[arg-type]
    freq = context.compounding_frequency
    convention = context.day_count_override or bond_day_count

    dp = float(dirty_price(flows, settlement, context, bond_day_count, coupon_brackets))
    if dp == 0.0:
        raise ValueError("Dirty price is zero; convexity is undefined.")

    weighted = 0.0

    for idx, cf in enumerate(flows):
        if cf.payment_date <= settlement:
            continue

        if coupon_brackets is not None:
            prev_c, next_c = coupon_brackets[idx]
        else:
            prev_c = next_c = None

        t = _year_fraction(settlement, cf.payment_date, convention, prev_c, next_c)
        df = _discount_factor_flat(ytm, t, freq)
        pv_cf = float(cf.total_amount) * df

        if freq is None:
            # Continuous: weight is t².
            weighted += (t ** 2) * pv_cf
        else:
            # Periodic: weight is t × (t + 1/m), denominator adds (1+y/m)².
            weighted += t * (t + 1.0 / freq) * pv_cf

    if freq is None:
        convexity = weighted / dp
    else:
        convexity = weighted / (dp * (1.0 + ytm / freq) ** 2)

    dollar_convexity = convexity * dp

    return ConvexityResult(
        convexity=Decimal(str(round(convexity, 8))),
        dollar_convexity=Decimal(str(round(dollar_convexity, 8))),
    )


def bump_convexity(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    bump_bp: float = 100.0,
) -> Decimal:
    """Finite-difference convexity cross-check.

    C_fd = (P(y+Δy) + P(y−Δy) − 2·P(y)) / (P(y) · Δy²)

    Parameters
    ----------
    bump_bp:
        Bump size in basis points (default 100 bp = 1 %).

    Returns
    -------
    Decimal
        Finite-difference convexity.
    """
    if not context.is_flat_yield:
        raise ValueError("bump_convexity requires a flat yield context.")

    bump = bump_bp / 10_000.0
    ytm = float(context.yield_value)  # type: ignore[arg-type]

    def ctx_at(y: float) -> ValuationContext:
        return ValuationContext(
            settlement_date=context.settlement_date,
            yield_value=Decimal(str(y)),
            compounding_frequency=context.compounding_frequency,
            quote_type=context.quote_type,
            day_count_override=context.day_count_override,
        )

    p_mid = float(dirty_price(flows, settlement, context, bond_day_count, coupon_brackets))
    p_up  = float(dirty_price(flows, settlement, ctx_at(ytm + bump), bond_day_count, coupon_brackets))
    p_dn  = float(dirty_price(flows, settlement, ctx_at(ytm - bump), bond_day_count, coupon_brackets))

    if p_mid == 0.0:
        raise ValueError("Dirty price is zero.")

    c_fd = (p_up + p_dn - 2.0 * p_mid) / (p_mid * bump ** 2)

    return Decimal(str(round(c_fd, 8)))


def price_approximation(
    dirty_price_value: Decimal,
    modified_duration: Decimal,
    convexity: Decimal,
    yield_shift: Decimal,
) -> Decimal:
    """Second-order price change approximation.

    ΔP ≈ −ModDur × P × Δy + ½ × C × P × Δy²

    Parameters
    ----------
    dirty_price_value:
        Current dirty price.
    modified_duration:
        Modified duration (dimensionless).
    convexity:
        Annualised convexity.
    yield_shift:
        Change in yield (e.g. Decimal("0.01") for +100 bp).

    Returns
    -------
    Decimal
        Approximate new dirty price.
    """
    p  = float(dirty_price_value)
    md = float(modified_duration)
    cx = float(convexity)
    dy = float(yield_shift)

    delta_p = -md * p * dy + 0.5 * cx * p * dy ** 2
    return Decimal(str(round(p + delta_p, 8)))
