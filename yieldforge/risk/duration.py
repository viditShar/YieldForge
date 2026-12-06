"""Duration and DV01 calculations.

Design notes
------------
* All calculations call PricingCore directly — no re-implementation of
  discounting.  Macaulay duration accumulates time-weighted present values;
  modified duration is Macaulay / (1 + y/m); DV01 is ModDur × DirtyPrice × 0.0001.
* DV01 is expressed per 100 face value.  Use scale_dv01_to_notional() to
  convert to a position notional.
* The bump-and-reprice DV01 (±1 bp) is exposed as dv01_bump() for cross-checking
  in tests; it is not the primary production function.

Macaulay duration
-----------------
  Mac_D = Σ [ t_i × PV(CF_i) ] / Dirty_Price

  where t_i is the year fraction from settlement to cash flow i.

Modified duration
-----------------
  Mod_D = Mac_D / (1 + y / m)    (periodic compounding)
  Mod_D = Mac_D                   (continuous compounding, since d/dy of e^-yt = -t)

DV01 (Dollar Value of 01)
-------------------------
  DV01 = Mod_D × Dirty_Price × 0.0001   (per 100 face)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from yieldforge.conventions.day_count import day_count_fraction
from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price, _discount_factor_flat, _year_fraction


@dataclass(frozen=True, slots=True)
class DurationResult:
    """Container for duration and DV01 results."""
    macaulay_duration: Decimal    # In years.
    modified_duration: Decimal    # Dimensionless (% change in price per 1 unit yield change).
    dv01_per_100_face: Decimal    # $ change per bp per 100 face.


def compute_duration(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
) -> DurationResult:
    """Compute Macaulay duration, modified duration, and DV01.

    Parameters
    ----------
    flows:
        Cash-flow schedule (future flows only; past flows are ignored).
    settlement:
        Pricing settlement date.
    context:
        Must have yield_value set (flat-yield mode).
    bond_day_count:
        Bond's day-count convention.
    coupon_brackets:
        Required for ACT/ACT ICMA.

    Returns
    -------
    DurationResult
    """
    if not context.is_flat_yield:
        raise ValueError("Duration requires a flat yield (yield_value) context.")

    ytm = float(context.yield_value)  # type: ignore[arg-type]
    freq = context.compounding_frequency
    convention = context.day_count_override or bond_day_count

    dp = float(dirty_price(flows, settlement, context, bond_day_count, coupon_brackets))

    if dp == 0.0:
        raise ValueError("Dirty price is zero; duration is undefined.")

    weighted_time = 0.0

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
        weighted_time += t * pv_cf

    macaulay = weighted_time / dp

    # Modified duration.
    if freq is None:
        # Continuous compounding: Mod_D = Mac_D.
        modified = macaulay
    else:
        modified = macaulay / (1.0 + ytm / freq)

    # DV01 per 100 face.
    # dirty_price is in face-value units; normalise to per-100.
    # Assuming face_value is embedded in flow amounts, we express DV01
    # as a dollar amount on a 100-unit face:
    face_scalar = 100.0 / dp * dp  # Simplifies to 100 scale applied via face.
    # Standard: DV01 = ModDur × DirtyPrice × 0.0001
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
) -> Decimal:
    """DV01 computed by bumping the yield by ±1 bp and repricing.

    This is the finite-difference cross-check used in tests.

    Returns
    -------
    Decimal
        (P(y - Δy) - P(y + Δy)) / 2  where Δy = bump_bp / 10_000.
    """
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

    p_up = float(dirty_price(flows, settlement, ctx_at(ytm + bump), bond_day_count, coupon_brackets))
    p_dn = float(dirty_price(flows, settlement, ctx_at(ytm - bump), bond_day_count, coupon_brackets))
    # Central difference gives price change for bump_bp basis points.
    # Normalise to change per 1 bp to make this directly comparable to
    # DV01 = ModDur × Price × 0.0001 regardless of bump size.
    dv01 = (p_dn - p_up) / (2.0 * bump_bp)

    return Decimal(str(round(dv01, 8)))


def scale_dv01_to_notional(dv01_per_100: Decimal, notional: Decimal) -> Decimal:
    """Scale a per-100-face DV01 to a position notional.

    Parameters
    ----------
    dv01_per_100:
        DV01 per 100 face value.
    notional:
        The face-value notional of the position.

    Returns
    -------
    Decimal
        DV01 for the full position.
    """
    return dv01_per_100 * notional / Decimal("100")
