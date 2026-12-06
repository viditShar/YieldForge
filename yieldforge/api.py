"""High-level pricing facade.

The low-level functions (dirty_price, yield_to_price, compute_duration, ...)
require coupon_frequency, issue_date and first_ref_period to be passed
separately for ACT/ACT ICMA bonds.  That is easy to forget and easy to get
wrong.  This module is the single intended entry point: it derives every
parameter from the BondSpec and ValuationContext, validates them, and
dispatches to the right lower-level functions.

Usage
-----
    from yieldforge.api import price, solve_yield, risk_measures

    result = price(spec, ctx)          # dirty, clean, accrued
    ytm    = solve_yield(spec, ctx, clean_target)
    risk   = risk_measures(spec, ctx)  # duration, DV01, convexity

Batch repricing maps a list of contexts over one spec with no shared state.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yieldforge.accrued import AccruedResult, compute_accrued
from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price
from yieldforge.pricing.solver import price_to_yield, yield_to_price
from yieldforge.risk.convexity import ConvexityResult, compute_convexity
from yieldforge.risk.duration import DurationResult, compute_duration
from yieldforge.schedule import build_schedule, stub_ref_period
from yieldforge.validator import raise_if_invalid


@dataclass(frozen=True, slots=True)
class PriceResult:
    """Complete pricing output for one (bond, context) pair."""
    dirty_price: Decimal
    clean_price: Decimal
    accrued: AccruedResult
    cash_flows: tuple  # tuple[CashFlow, ...]


def _icma_kwargs(spec: BondSpec) -> dict:
    """ICMA-only kwargs derived once from the spec."""
    if spec.day_count != "ACT/ACT ICMA":
        return {}
    ref = stub_ref_period(spec)
    return {
        "coupon_frequency": spec.coupon_frequency,
        "issue_date": spec.issue_date,
        "first_ref_period": ref,
    }


def price(spec: BondSpec, ctx: ValuationContext) -> PriceResult:
    """Price a bond: dirty price, clean price, accrued interest.

    Validates the (spec, ctx) pair first, then builds the schedule and
    discounts.  For ICMA bonds the reference periods are derived from the
    schedule so callers never wire them manually.
    """
    raise_if_invalid(spec, ctx)

    flows = build_schedule(spec)
    accrued = compute_accrued(spec, ctx.settlement_date)
    kw = _icma_kwargs(spec)

    dp = dirty_price(
        flows, ctx.settlement_date, ctx, spec.day_count, **kw
    )
    cp = dp - accrued.accrued_interest

    return PriceResult(
        dirty_price=dp,
        clean_price=cp,
        accrued=accrued,
        cash_flows=tuple(flows),
    )


def solve_yield(
    spec: BondSpec,
    ctx: ValuationContext,
    target_clean: Decimal,
) -> Decimal:
    """Solve YTM from a target CLEAN price.  Accrued is added internally."""
    raise_if_invalid(spec, ctx)

    flows = build_schedule(spec)
    accrued = compute_accrued(spec, ctx.settlement_date)
    target_dirty = target_clean + accrued.accrued_interest
    kw = _icma_kwargs(spec)

    return price_to_yield(
        flows, ctx.settlement_date, target_dirty, ctx, spec.day_count, **kw
    )


def risk_measures(
    spec: BondSpec,
    ctx: ValuationContext,
) -> tuple[DurationResult, ConvexityResult, Decimal]:
    """Compute duration/DV01, convexity, and the current dirty price.

    Returns (duration, convexity, dirty_price).
    """
    raise_if_invalid(spec, ctx)

    flows = build_schedule(spec)
    accrued = compute_accrued(spec, ctx.settlement_date)
    kw = _icma_kwargs(spec)

    dp = dirty_price(flows, ctx.settlement_date, ctx, spec.day_count, **kw)
    dur = compute_duration(
        flows, ctx.settlement_date, ctx, spec.day_count, **kw
    )
    cx = compute_convexity(
        flows, ctx.settlement_date, ctx, spec.day_count, **kw
    )
    return dur, cx, dp
