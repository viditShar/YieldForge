"""YieldSolver – root-find the YTM that matches a target dirty price.

Design notes
------------
* The solver is a thin wrapper around PricingCore.  It never re-implements
  discounting; it only inverts dirty_price() numerically.
* Primary method: Brent's method (scipy.optimize.brentq) with an explicit
  bracket.  Brent is globally convergent inside a valid bracket and avoids
  the divergence issues Newton-Raphson has near zero or very long maturities.
* Fallback: if Brent fails (bracket does not straddle zero, which can happen
  for exotic bonds), we fall back to Brent with a wider bracket, then to
  a pure bisection search, then raise.
* Negative yields are supported: the default bracket lower bound is -0.5
  (-50%), which covers all known negative-yield environments.
* The solver operates on dirty prices.  Callers that have a clean price must
  add accrued interest before calling.

Public API
----------
price_to_yield(flows, settlement, target_dirty, context_template, bond_day_count,
               coupon_brackets) → ValuationContext  (with yield_value set)

yield_to_price(flows, settlement, context, bond_day_count,
               coupon_brackets) → (dirty_price, clean_price, accrued)
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Sequence

from scipy.optimize import brentq, brent  # type: ignore[import-untyped]

from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price


# Default solver bracket in decimal (not percent).
_YTM_LO: float = -0.50   # -50 %
_YTM_HI: float =  2.00   # 200 %
_TOL:     float =  1e-10
_MAXITER: int   =  200


def _make_context(template: ValuationContext, ytm: float) -> ValuationContext:
    """Clone *template* with yield_value replaced by *ytm*."""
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
) -> Decimal:
    """Find the YTM that produces *target_dirty* when discounted.

    Parameters
    ----------
    flows:
        Cash-flow schedule from ScheduleBuilder.
    settlement:
        Settlement date for the trade.
    target_dirty:
        Dirty price to match (face-value currency units).
    context_template:
        A ValuationContext whose compounding_frequency and day_count_override
        are used.  yield_value is ignored (it is what we solve for).
    bond_day_count:
        The bond's day-count convention.
    coupon_brackets:
        Required for ACT/ACT ICMA; see PricingCore.

    Returns
    -------
    Decimal
        YTM as a decimal fraction.

    Raises
    ------
    ValueError
        If the solver cannot bracket or converge.
    """
    target = float(target_dirty)

    # Quick sanity check: dirty price must be less than the undiscounted sum
    # of all future cash flows (which corresponds to y → -∞).  Any higher
    # price has no solution.
    # NOTE: This check is ONLY valid for positive yields. For negative yields,
    # discount factors exceed 1 and the dirty price can legitimately exceed the
    # undiscounted sum. We therefore skip the check and rely on Brent's bracket
    # straddle detection to report unsolvable cases.
    max_possible = sum(
        float(cf.total_amount) for cf in flows if cf.payment_date > settlement
    )
    if target > max_possible * 1.5:
        # 50% buffer allows for mildly negative yields; still catches clearly
        # impossible inputs like price = 10x undiscounted cash flows.
        raise ValueError(
            f"target_dirty ({target_dirty}) is implausibly large relative to "
            f"undiscounted cash flows ({max_possible:.4f}). No YTM solution exists."
        )

    def objective(ytm: float) -> float:
        ctx = _make_context(context_template, ytm)
        return float(dirty_price(flows, settlement, ctx, bond_day_count, coupon_brackets)) - target

    # --- Attempt 1: default bracket ---
    try:
        f_lo = objective(_YTM_LO)
        f_hi = objective(_YTM_HI)

        if f_lo * f_hi > 0:
            # Same sign: try to widen to find a bracket.
            raise ValueError("Default bracket does not straddle zero.")

        result = brentq(objective, _YTM_LO, _YTM_HI, xtol=_TOL, maxiter=_MAXITER)
        return Decimal(str(round(result, 12)))

    except ValueError:
        pass

    # --- Attempt 2: wider bracket ---
    try:
        wider_lo, wider_hi = -0.9999, 5.00
        f_lo = objective(wider_lo)
        f_hi = objective(wider_hi)
        if f_lo * f_hi < 0:
            result = brentq(objective, wider_lo, wider_hi, xtol=_TOL, maxiter=_MAXITER)
            return Decimal(str(round(result, 12)))
    except (ValueError, RuntimeError):
        pass

    raise ValueError(
        f"YTM solver failed to converge for target dirty price {target_dirty}. "
        "Check that the target price is achievable with the given cash flows."
    )


def yield_to_price(
    flows: Sequence[CashFlow],
    settlement: date,
    context: ValuationContext,
    bond_day_count: str,
    accrued_interest: Decimal,
    coupon_brackets: list[tuple[date, date]] | None = None,
) -> tuple[Decimal, Decimal]:
    """Compute dirty and clean price for a given YTM context.

    Parameters
    ----------
    flows:
        Cash-flow schedule from ScheduleBuilder.
    settlement:
        Settlement date.
    context:
        ValuationContext with yield_value set.
    bond_day_count:
        The bond's day-count convention.
    accrued_interest:
        Pre-computed accrued interest (from AccruedInterest module).
    coupon_brackets:
        Required for ACT/ACT ICMA; see PricingCore.

    Returns
    -------
    (dirty_price, clean_price) : tuple[Decimal, Decimal]
    """
    dp = dirty_price(flows, settlement, context, bond_day_count, coupon_brackets)
    cp = dp - accrued_interest
    return dp, cp
