"""YieldSolver – root-find the YTM that matches a target dirty price.

Design notes
------------
* The solver is a thin wrapper around PricingCore.  It never re-implements
  discounting; it only inverts dirty_price() numerically.
* Primary method: Brent's method (scipy.optimize.brentq) with explicit bracket.
* Fallback: wider bracket [-0.9999, 5.00], then raises.
* The solver catches only the bracket-straddle ValueError from brentq, not
  arbitrary ValueErrors from dirty_price (which would hide real bugs).
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Sequence

from scipy.optimize import brentq  # type: ignore[import-untyped]

from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price


_YTM_LO: float = -0.50
_YTM_HI: float =  2.00
_TOL:     float =  1e-10
_MAXITER: int   =  200


def _make_context(template: ValuationContext, ytm: float) -> ValuationContext:
    return ValuationContext(
        settlement_date=template.settlement_date,
        yield_value=Decimal(str(ytm)),
        curve=None,
        compounding_frequency=template.compounding_frequency,
        quote_type=template.quote_type,
        day_count_override=template.day_count_override,
    )


def price_to_yield(
    flows: Sequence[CashFlow],
    settlement: date,
    target_dirty: Decimal,
    context_template: ValuationContext,
    bond_day_count: str,
    coupon_brackets: list[tuple[date, date]] | None = None,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
) -> Decimal:
    """Find the YTM that produces *target_dirty* when discounted.

    Parameters
    ----------
    coupon_frequency, issue_date:
        Required for ACT/ACT ICMA bonds; pass spec.coupon_frequency and
        spec.issue_date.
    """
    target = float(target_dirty)

    # Sanity guard: catch prices that are clearly impossible (> 1.5× undiscounted
    # sum).  The 1.5× factor allows negative-yield bonds where DF > 1.
    max_possible = sum(
        float(cf.total_amount) for cf in flows if cf.payment_date > settlement
    )
    if target > max_possible * 1.5:
        raise ValueError(
            f"target_dirty ({target_dirty}) is implausibly large relative to "
            f"undiscounted cash flows ({max_possible:.4f}). No YTM solution exists."
        )

    def _price_at(ytm: float) -> float:
        ctx = _make_context(context_template, ytm)
        return float(dirty_price(
            flows, settlement, ctx, bond_day_count,
            coupon_brackets, coupon_frequency, issue_date,
        ))

    def objective(ytm: float) -> float:
        return _price_at(ytm) - target

    # Attempt 1: default bracket.
    f_lo = objective(_YTM_LO)
    f_hi = objective(_YTM_HI)

    if f_lo * f_hi <= 0:
        result = brentq(objective, _YTM_LO, _YTM_HI, xtol=_TOL, maxiter=_MAXITER)
        return Decimal(str(round(result, 12)))

    # Attempt 2: wider bracket.
    wider_lo, wider_hi = -0.9999, 5.00
    f_lo2 = objective(wider_lo)
    f_hi2 = objective(wider_hi)
    if f_lo2 * f_hi2 <= 0:
        result = brentq(objective, wider_lo, wider_hi, xtol=_TOL, maxiter=_MAXITER)
        return Decimal(str(round(result, 12)))

    raise ValueError(
        f"YTM solver failed: no bracket found for target dirty price {target_dirty}. "
        "Check that the target price is achievable with the given cash flows."
    )


def yield_to_price(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    accrued_interest: Decimal,
    coupon_brackets: list[tuple[date, date]] | None = None,
    coupon_frequency: int | None = None,
    issue_date: date | None = None,
) -> tuple[Decimal, Decimal]:
    """Compute dirty and clean price for a given YTM context.

    Parameters
    ----------
    coupon_frequency, issue_date:
        Required for ACT/ACT ICMA bonds.
    """
    dp = dirty_price(
        flows, settlement, context, bond_day_count,
        coupon_brackets, coupon_frequency, issue_date,
    )
    cp = dp - accrued_interest
    return dp, cp
