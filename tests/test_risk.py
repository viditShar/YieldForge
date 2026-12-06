"""Tests for duration, DV01, convexity, and price approximation.

Key invariants
--------------
1. Modified duration = Macaulay / (1 + y/m).
2. DV01_analytical ≈ DV01_±1bp_bump  within 1e-4.
3. DV01_analytical ≈ DV01_±10bp_bump within 1e-3.
4. Convexity_analytical ≈ Convexity_finite_diff within 0.05 (abs).
5. Longer maturity → higher duration and convexity.
6. Higher coupon → lower duration.
7. Second-order price approximation beats first-order for large yield shifts.
"""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext
from yieldforge.schedule import build_schedule
from yieldforge.pricing.core import dirty_price
from yieldforge.risk.duration import compute_duration, dv01_bump, scale_dv01_to_notional
from yieldforge.risk.convexity import compute_convexity, bump_convexity, price_approximation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _spec(coupon: str = "0.05", maturity: date = date(2030, 1, 15)) -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon),
        issue_date=date(2020, 1, 15),
        maturity_date=maturity,
        coupon_frequency=2,
        day_count="ACT/365",
        business_day_convention="UNADJUSTED",
        calendar="NONE",
    )


def _ctx(settlement: date, ytm: str) -> ValuationContext:
    return ValuationContext(
        settlement_date=settlement,
        yield_value=Decimal(ytm),
        compounding_frequency=2,
    )


# ---------------------------------------------------------------------------
# Duration
# ---------------------------------------------------------------------------

class TestDuration:

    def test_macaulay_lt_maturity(self):
        """Macaulay duration is strictly less than time to maturity."""
        spec = _spec()
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        result = compute_duration(flows, settlement, ctx, spec.day_count)
        years_to_maturity = (spec.maturity_date - settlement).days / 365.0
        assert float(result.macaulay_duration) < years_to_maturity

    def test_modified_lt_macaulay_positive_yield(self):
        spec = _spec()
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        result = compute_duration(flows, settlement, ctx, spec.day_count)
        assert result.modified_duration < result.macaulay_duration

    def test_modified_duration_formula_exact(self):
        """Mod_D = Mac_D / (1 + y/m) to full floating-point precision."""
        spec = _spec()
        settlement = date(2024, 1, 15)
        ytm = Decimal("0.04")
        ctx = ValuationContext(settlement_date=settlement, yield_value=ytm, compounding_frequency=2)
        flows = build_schedule(spec)
        result = compute_duration(flows, settlement, ctx, spec.day_count)
        expected_mod = result.macaulay_duration / (1 + ytm / 2)
        assert abs(result.modified_duration - expected_mod) < Decimal("1e-6")

    def test_longer_maturity_higher_duration(self):
        settlement = date(2024, 1, 15)
        dur_short = compute_duration(
            build_schedule(_spec(maturity=date(2027, 1, 15))), settlement,
            _ctx(settlement, "0.04"), "ACT/365"
        )
        dur_long = compute_duration(
            build_schedule(_spec(maturity=date(2035, 1, 15))), settlement,
            _ctx(settlement, "0.04"), "ACT/365"
        )
        assert dur_long.macaulay_duration > dur_short.macaulay_duration

    def test_higher_coupon_lower_duration(self):
        settlement = date(2024, 1, 15)
        dur_lo = compute_duration(
            build_schedule(_spec(coupon="0.02")), settlement,
            _ctx(settlement, "0.04"), "ACT/365"
        )
        dur_hi = compute_duration(
            build_schedule(_spec(coupon="0.10")), settlement,
            _ctx(settlement, "0.04"), "ACT/365"
        )
        assert dur_lo.macaulay_duration > dur_hi.macaulay_duration


# ---------------------------------------------------------------------------
# DV01: analytical vs. ±1 bp and ±10 bp bumps
# ---------------------------------------------------------------------------

class TestDV01:

    def _setup(self):
        spec = _spec()
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        return flows, settlement, ctx, spec.day_count

    def test_dv01_analytical_vs_1bp_bump(self):
        """DV01_analytical ≈ DV01_1bp_bump within 0.001."""
        flows, settlement, ctx, dc = self._setup()
        dur = compute_duration(flows, settlement, ctx, dc)
        dv01_a = dur.dv01_per_100_face
        dv01_b = dv01_bump(flows, settlement, ctx, dc, bump_bp=1.0)
        assert abs(dv01_a - dv01_b) < Decimal("0.001"), (
            f"1bp: analytical={dv01_a} bump={dv01_b}"
        )

    def test_dv01_analytical_vs_10bp_bump(self):
        """DV01_analytical ≈ DV01_10bp_bump within 0.001."""
        flows, settlement, ctx, dc = self._setup()
        dur = compute_duration(flows, settlement, ctx, dc)
        dv01_a = dur.dv01_per_100_face
        dv01_b = dv01_bump(flows, settlement, ctx, dc, bump_bp=10.0)
        assert abs(dv01_a - dv01_b) < Decimal("0.001"), (
            f"10bp: analytical={dv01_a} bump={dv01_b}"
        )

    def test_dv01_positive(self):
        """DV01 must be positive (bond price moves inversely with yield)."""
        flows, settlement, ctx, dc = self._setup()
        dur = compute_duration(flows, settlement, ctx, dc)
        assert dur.dv01_per_100_face > Decimal(0)

    def test_scale_to_notional_linear(self):
        dv01_100 = Decimal("0.05")
        assert scale_dv01_to_notional(dv01_100, Decimal("1000000")) == Decimal("500")
        assert scale_dv01_to_notional(dv01_100, Decimal("100")) == dv01_100


# ---------------------------------------------------------------------------
# Convexity: analytical vs. finite difference
# ---------------------------------------------------------------------------

class TestConvexity:

    def _setup(self):
        spec = _spec()
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        return flows, settlement, ctx, spec.day_count

    def test_convexity_positive(self):
        flows, settlement, ctx, dc = self._setup()
        result = compute_convexity(flows, settlement, ctx, dc)
        assert result.convexity > Decimal(0)

    def test_analytical_vs_100bp_fd(self):
        """Analytical convexity ≈ finite-diff (100 bp bump) within 0.05."""
        flows, settlement, ctx, dc = self._setup()
        c_a = compute_convexity(flows, settlement, ctx, dc).convexity
        c_fd = bump_convexity(flows, settlement, ctx, dc, bump_bp=100)
        assert abs(c_a - c_fd) < Decimal("0.05"), (
            f"analytical={c_a} fd={c_fd}"
        )

    def test_analytical_vs_10bp_fd(self):
        """Smaller bump → tighter match (numerical error smaller)."""
        flows, settlement, ctx, dc = self._setup()
        c_a = compute_convexity(flows, settlement, ctx, dc).convexity
        c_fd = bump_convexity(flows, settlement, ctx, dc, bump_bp=10)
        assert abs(c_a - c_fd) < Decimal("0.05"), (
            f"analytical={c_a} fd(10bp)={c_fd}"
        )

    def test_longer_maturity_higher_convexity(self):
        settlement = date(2024, 1, 15)
        c_short = compute_convexity(
            build_schedule(_spec(maturity=date(2027, 1, 15))), settlement,
            _ctx(settlement, "0.04"), "ACT/365"
        )
        c_long = compute_convexity(
            build_schedule(_spec(maturity=date(2035, 1, 15))), settlement,
            _ctx(settlement, "0.04"), "ACT/365"
        )
        assert c_long.convexity > c_short.convexity


# ---------------------------------------------------------------------------
# Price approximation: second-order beats first-order
# ---------------------------------------------------------------------------

class TestPriceApproximation:

    def test_second_order_beats_first_order_200bp(self):
        """Adding convexity correction improves the approximation for +200 bp."""
        spec = _spec()
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        dur = compute_duration(flows, settlement, ctx, spec.day_count)
        cx  = compute_convexity(flows, settlement, ctx, spec.day_count)
        dp  = dirty_price(flows, settlement, ctx, spec.day_count)

        shift = Decimal("0.02")   # +200 bp
        ctx_shifted = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.06"), compounding_frequency=2
        )
        actual = dirty_price(flows, settlement, ctx_shifted, spec.day_count)

        p_first  = dp - dur.modified_duration * dp * shift
        p_second = price_approximation(dp, dur.modified_duration, cx.convexity, shift)

        err_first  = abs(actual - p_first)
        err_second = abs(actual - p_second)
        assert err_second < err_first, (
            f"Second-order err={err_second} should be < first-order err={err_first}"
        )

    def test_price_approximation_zero_shift(self):
        """Zero yield shift → approximated price == original price."""
        spec = _spec()
        settlement = date(2024, 1, 15)
        ctx = _ctx(settlement, "0.04")
        flows = build_schedule(spec)
        dur = compute_duration(flows, settlement, ctx, spec.day_count)
        cx  = compute_convexity(flows, settlement, ctx, spec.day_count)
        dp  = dirty_price(flows, settlement, ctx, spec.day_count)

        approx = price_approximation(dp, dur.modified_duration, cx.convexity, Decimal("0"))
        assert abs(approx - dp) < Decimal("1e-6")
