"""Convexity and second-order price approximation.

Convexity (periodic):   C = Σ [ t_i×(t_i+1/m)×PV(CF_i) ] / (P×(1+y/m)²)
Convexity (continuous): C = Σ [ t_i²×PV(CF_i) ] / P
Price approx:           ΔP ≈ −ModDur×P×Δy + ½×C×P×Δy²
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import (
    dirty_price,
    _build_icma_time_map,
    _discount_factor_flat,
    _year_fraction,
)


@dataclass(frozen=True, slots=True)
class ConvexityResult:
    convexity: Decimal
    dollar_convexity: Decimal


def compute_convexity(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
    first_ref_period: tuple[date, date] | None = None,
) -> ConvexityResult:
    """Compute annualised convexity analytically.

    Parameters
    ----------
    coupon_frequency, issue_date, first_ref_period:
        Required when bond_day_count is ACT/ACT ICMA; prefer the api facade.
    """
    if not context.is_flat_yield:
        raise ValueError("Convexity requires a flat yield (yield_value) context.")

    ytm = float(context.yield_value)  # type: ignore[arg-type]
    freq = context.compounding_frequency
    convention = context.day_count_override or bond_day_count

    dp = float(dirty_price(
        flows, settlement, context, bond_day_count,
        coupon_brackets, coupon_frequency, issue_date, first_ref_period,
    ))
    if dp == 0.0:
        raise ValueError("Dirty price is zero; convexity is undefined.")

    if convention == "ACT/ACT ICMA":
        if coupon_frequency is None or issue_date is None:
            raise ValueError("ACT/ACT ICMA requires coupon_frequency and issue_date.")
        time_map = _build_icma_time_map(
            flows, settlement, coupon_frequency, issue_date, first_ref_period
        )
    else:
        time_map = {}

    weighted = 0.0

    for idx, cf in enumerate(flows):
        if cf.payment_date <= settlement:
            continue

        if convention == "ACT/ACT ICMA":
            t = time_map[cf.payment_date]
        else:
            prev_c, next_c = (coupon_brackets[idx] if coupon_brackets else (None, None))
            t = _year_fraction(settlement, cf.payment_date, convention, prev_c, next_c)

        df = _discount_factor_flat(ytm, t, freq)
        pv_cf = float(cf.total_amount) * df

        if freq is None:
            weighted += (t ** 2) * pv_cf
        else:
            weighted += t * (t + 1.0 / freq) * pv_cf

    if freq is None:
        convexity = weighted / dp
    else:
        convexity = weighted / (dp * (1.0 + ytm / freq) ** 2)

    return ConvexityResult(
        convexity=Decimal(str(round(convexity, 8))),
        dollar_convexity=Decimal(str(round(convexity * dp, 8))),
    )


def bump_convexity(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    bump_bp: float = 100.0,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
    first_ref_period: tuple[date, date] | None = None,
) -> Decimal:
    """Finite-difference convexity: (P_up + P_dn − 2P) / (P × Δy²)."""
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

    kw = dict(coupon_frequency=coupon_frequency, issue_date=issue_date,
              first_ref_period=first_ref_period)
    p_mid = float(dirty_price(flows, settlement, context,       bond_day_count, coupon_brackets, **kw))
    p_up  = float(dirty_price(flows, settlement, ctx_at(ytm+bump), bond_day_count, coupon_brackets, **kw))
    p_dn  = float(dirty_price(flows, settlement, ctx_at(ytm-bump), bond_day_count, coupon_brackets, **kw))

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
    """ΔP ≈ −ModDur×P×Δy + ½×C×P×Δy²  →  returns approximate new price."""
    p  = float(dirty_price_value)
    md = float(modified_duration)
    cx = float(convexity)
    dy = float(yield_shift)
    return Decimal(str(round(p - md * p * dy + 0.5 * cx * p * dy ** 2, 8)))
