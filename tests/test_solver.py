"""Tests for YieldSolver: round-trip, convergence, and edge cases.

Covers
------
* Round-trip: price_to_yield(yield_to_price(ytm)) == ytm, within 1e-8.
* Zero-coupon round-trip.
* Negative yield round-trip.
* Very long maturity (50-year bond) convergence.
* Solver raises when no solution exists (price > sum of all cash flows).
* clean = dirty − accrued at coupon-date boundary.
* Par yield → clean price ≈ face on coupon date.
"""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext
from yieldforge.schedule import build_schedule
from yieldforge.accrued import compute_accrued
from yieldforge.pricing.core import dirty_price
from yieldforge.pricing.solver import price_to_yield, yield_to_price


ROUND_TRIP_TOL = Decimal("1e-8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _spec(
    coupon: str = "0.05",
    maturity: date = date(2030, 1, 15),
    day_count: str = "30/360 US",
    freq: int = 2,
) -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon),
        issue_date=date(2020, 1, 15),
        maturity_date=maturity,
        coupon_frequency=freq,  # type: ignore[arg-type]
        day_count=day_count,
        business_day_convention="UNADJUSTED",
        calendar="NONE",
    )


def _ctx(settlement: date, ytm: str, freq: int = 2) -> ValuationContext:
    return ValuationContext(
        settlement_date=settlement,
        yield_value=Decimal(ytm),
        compounding_frequency=freq,
    )


# ---------------------------------------------------------------------------
# Round-trip tests: yield → price → yield
# ---------------------------------------------------------------------------

class TestRoundTrip:

    @pytest.mark.parametrize("ytm_str,coupon_str", [
        ("0.03",  "0.05"),    # Premium bond.
        ("0.05",  "0.05"),    # Par bond.
        ("0.07",  "0.05"),    # Discount bond.
        ("0.001", "0.05"),    # Near-zero yield.
        ("0.10",  "0.02"),    # High yield, low coupon.
        ("0.08",  "0.08"),    # Par, high coupon.
    ])
    def test_round_trip_30_360_semi(self, ytm_str: str, coupon_str: str):
        spec = _spec(coupon=coupon_str)
        settlement = date(2024, 7, 15)
        ctx = _ctx(settlement, ytm_str)
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, cp = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal(ytm_str)) < ROUND_TRIP_TOL, (
            f"ytm={ytm_str} coupon={coupon_str}: solved={solved}"
        )

    def test_round_trip_act365_annual(self):
        spec = _spec(day_count="ACT/365", freq=1)
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.045", freq=1)
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal("0.045")) < ROUND_TRIP_TOL

    def test_round_trip_act_act_semi(self):
        spec = _spec(day_count="ACT/ACT ICMA")
        settlement = date(2024, 4, 15)
        ctx = _ctx(settlement, "0.035")
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai,
                                coupon_frequency=spec.coupon_frequency,
                                issue_date=spec.issue_date)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count,
                                coupon_frequency=spec.coupon_frequency,
                                issue_date=spec.issue_date)
        assert abs(solved - Decimal("0.035")) < ROUND_TRIP_TOL

    def test_round_trip_zero_coupon(self):
        spec = _spec(coupon="0", day_count="ACT/365", freq=1)
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.03", freq=1)
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal("0.03")) < ROUND_TRIP_TOL

    def test_round_trip_negative_yield(self):
        spec = _spec(coupon="0.01")
        settlement = date(2024, 7, 15)
        ctx = _ctx(settlement, "-0.005")  # −50 bp
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal("-0.005")) < ROUND_TRIP_TOL

    def test_round_trip_50_year_bond(self):
        """Very long maturity: Brent must still converge."""
        spec = _spec(maturity=date(2074, 1, 15))
        settlement = date(2024, 7, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal("0.04")) < ROUND_TRIP_TOL


# ---------------------------------------------------------------------------
# yield_to_price properties
# ---------------------------------------------------------------------------

class TestYieldToPrice:

    def test_clean_equals_dirty_minus_accrued(self):
        spec = _spec()
        settlement = date(2024, 4, 15)   # Mid-period.
        ctx = _ctx(settlement, "0.05")
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, cp = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        assert abs((dp - ai) - cp) < Decimal("1e-10")

    def test_par_yield_on_coupon_date_gives_par_clean(self):
        """Clean price at par yield, settlement on coupon date = face value."""
        spec = _spec()
        settlement = date(2024, 7, 15)   # On coupon date.
        ctx = _ctx(settlement, "0.05")
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        assert ai == Decimal(0), "Accrued must be zero on coupon date."
        _, cp = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        assert abs(cp - Decimal("1000")) < Decimal("0.01")

    def test_accrued_zero_on_coupon_date(self):
        """Explicitly verify accrued = 0 when settlement == coupon date."""
        spec = _spec()
        for coupon_date in [date(2024, 1, 15), date(2024, 7, 15)]:
            ai = compute_accrued(spec, coupon_date).accrued_interest
            assert ai == Decimal(0), f"Accrued should be 0 on {coupon_date}"

    def test_dirty_gt_clean_mid_period(self):
        """Between coupon dates, dirty > clean (positive accrued)."""
        spec = _spec()
        settlement = date(2024, 4, 15)
        ctx = _ctx(settlement, "0.05")
        flows = build_schedule(spec)
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, cp = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        assert dp > cp
        assert ai > Decimal(0)


# ---------------------------------------------------------------------------
# Solver edge cases and error handling
# ---------------------------------------------------------------------------

class TestSolverEdgeCases:

    def test_price_above_max_raises(self):
        """Price far above sum of cash flows has no solution; solver must raise."""
        spec = _spec()
        settlement = date(2024, 7, 15)
        flows = build_schedule(spec)
        total_cf = sum(float(cf.total_amount) for cf in flows
                       if cf.payment_date > settlement)
        # Set target to 10× undiscounted total — clearly impossible.
        impossible_price = Decimal(str(total_cf * 10))
        ctx = ValuationContext(
            settlement_date=settlement,
            yield_value=Decimal("0.05"),
            compounding_frequency=2,
        )
        with pytest.raises((ValueError, RuntimeError)):
            price_to_yield(flows, settlement, impossible_price, ctx, spec.day_count)
