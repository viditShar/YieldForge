"""Duration and DV01 calculations.

All calculations call PricingCore directly — no re-implementation of discounting.

Macaulay duration:  Mac_D = Σ [ t_i × PV(CF_i) ] / Dirty_Price
Modified duration:  Mod_D = Mac_D / (1 + y/m)   (continuous: Mod_D = Mac_D)
DV01:               DV01  = Mod_D × Dirty_Price × 0.0001   (per 100 face)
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
class DurationResult:
    macaulay_duration: Decimal
    modified_duration: Decimal
    dv01_per_100_face: Decimal


def compute_duration(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
    first_ref_period: tuple[date, date] | None = None,
) -> DurationResult:
    """Compute Macaulay duration, modified duration, and DV01.

    Parameters
    ----------
    coupon_frequency, issue_date, first_ref_period:
        Required when bond_day_count is ACT/ACT ICMA; prefer the api facade.
    """
    if not context.is_flat_yield:
        raise ValueError("Duration requires a flat yield (yield_value) context.")

    ytm = float(context.yield_value)  # type: ignore[arg-type]
    freq = context.compounding_frequency
    convention = context.day_count_override or bond_day_count

    dp = float(dirty_price(
        flows, settlement, context, bond_day_count,
        coupon_brackets, coupon_frequency, issue_date, first_ref_period,
    ))
    if dp == 0.0:
        raise ValueError("Dirty price is zero; duration is undefined.")

    # Pre-compute ICMA time map if needed.
    if convention == "ACT/ACT ICMA":
        if coupon_frequency is None or issue_date is None:
            raise ValueError("ACT/ACT ICMA requires coupon_frequency and issue_date.")
        time_map = _build_icma_time_map(
            flows, settlement, coupon_frequency, issue_date, first_ref_period
        )
    else:
        time_map = {}

    weighted_time = 0.0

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
        weighted_time += t * pv_cf

    macaulay = weighted_time / dp
    modified = macaulay if freq is None else macaulay / (1.0 + ytm / freq)
    dv01 = modified * dp * 0.0001

    return DurationResult(
        macaulay_duration=Decimal(str(round(macaulay, 8))),
        modified_duration=Decimal(str(round(modified, 8))),
        dv01_per_100_face=Decimal(str(round(dv01, 8))),
    )


def dv01_bump(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    bump_bp: float = 1.0,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
    first_ref_period: tuple[date, date] | None = None,
) -> Decimal:
    """DV01 by central-difference bump-and-reprice.  Returns change per 1 bp."""
    if not context.is_flat_yield:
        raise ValueError("dv01_bump requires a flat yield context.")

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
    p_up = float(dirty_price(flows, settlement, ctx_at(ytm + bump), bond_day_count, coupon_brackets, **kw))
    p_dn = float(dirty_price(flows, settlement, ctx_at(ytm - bump), bond_day_count, coupon_brackets, **kw))
    return Decimal(str(round((p_dn - p_up) / (2.0 * bump_bp), 8)))


def scale_dv01_to_notional(dv01_per_100: Decimal, notional: Decimal) -> Decimal:
    return dv01_per_100 * notional / Decimal("100")
