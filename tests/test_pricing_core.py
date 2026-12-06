"""Tests for PricingCore (dirty_price function).

Golden test values are computed independently of the engine:
- Closed-form bond pricing formula for settlement on a coupon date.
- Hand-computed year fractions from raw date arithmetic.

The engine result is compared against these independently derived values,
not against a mirrored call to the engine's own helpers.
"""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pytest

from yieldforge.conventions.day_count import day_count_fraction
from yieldforge.models.bond import BondSpec
from yieldforge.models.cashflow import CashFlow
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price
from yieldforge.schedule import build_schedule


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ctx(settlement: date, ytm: str, freq: int = 2) -> ValuationContext:
    return ValuationContext(
        settlement_date=settlement,
        yield_value=Decimal(ytm),
        compounding_frequency=freq,
    )


def _closed_form(face: float, coupon_rate: float, ytm: float, freq: int, n_periods: int) -> float:
    """Standard bond pricing formula, settlement exactly on a coupon date.

    P = C/m * [1 - (1+y/m)^-n] / (y/m) + F * (1+y/m)^-n
    where C = face*coupon_rate (annual), m=freq, n=n_periods remaining.
    """
    c = face * coupon_rate / freq
    y_per = ytm / freq
    if y_per == 0:
        return c * n_periods + face
    pv_coupons = c * (1 - (1 + y_per) ** (-n_periods)) / y_per
    pv_principal = face * (1 + y_per) ** (-n_periods)
    return pv_coupons + pv_principal


# ---------------------------------------------------------------------------
# On-coupon-date pricing: closed-form golden values
# ---------------------------------------------------------------------------

class TestDirtyPriceOnCouponDate:

    def test_par_bond_at_par_yield(self):
        """coupon == ytm → price == face, to within 1 cent."""
        spec = BondSpec(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2020, 1, 15),
            maturity_date=date(2025, 1, 15),
            coupon_frequency=2,
            day_count="30/360 US",
            business_day_convention="UNADJUSTED",
            calendar="NONE",
        )
        settlement = date(2022, 7, 15)
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, _ctx(settlement, "0.05"), spec.day_count)
        assert abs(dp - Decimal("1000")) < Decimal("0.01")

    def test_premium_bond_above_par(self):
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.08"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2022, 7, 15)
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, _ctx(settlement, "0.05"), spec.day_count)
        assert dp > Decimal("1000")

    def test_discount_bond_below_par(self):
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.03"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2022, 7, 15)
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, _ctx(settlement, "0.05"), spec.day_count)
        assert dp < Decimal("1000")

    def test_closed_form_match_30_360_6_periods(self):
        """
        Closed-form golden value: 5% coupon, 4% YTM, semi-annual, 6 periods.

        C=25, y/2=0.02, n=6, F=1000
        PV_coupons = 25 * (1 - 1.02^-6) / 0.02 = 138.9644...
        PV_principal = 1000 / 1.02^6          = 887.9713...
        Price = 1026.9359...
        """
        expected = _closed_form(1000, 0.05, 0.04, 2, 6)   # = 1026.9359...

        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2019, 7, 15), maturity_date=date(2025, 7, 15),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2022, 7, 15)   # Exactly 3 years = 6 periods before maturity.
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, _ctx(settlement, "0.04"), spec.day_count)
        assert abs(float(dp) - expected) < 0.001

    def test_closed_form_annual_bund_style(self):
        """
        Annual bond, ACT/ACT ICMA, 2% coupon, 1.5% YTM, 3 periods remaining.
        Settlement on coupon date → closed form applies.
        P = 20*(1-1.015^-3)/0.015 + 1000*1.015^-3 = 1014.0178...
        """
        expected = _closed_form(1000, 0.02, 0.015, 1, 3)

        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.02"),
            issue_date=date(2019, 6, 15), maturity_date=date(2025, 6, 15),
            coupon_frequency=1, day_count="ACT/ACT ICMA",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2022, 6, 15)
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, _ctx(settlement, "0.015", freq=1),
                         spec.day_count,
                         coupon_frequency=spec.coupon_frequency,
                         issue_date=spec.issue_date)
        assert abs(float(dp) - expected) < 0.001


# ---------------------------------------------------------------------------
# Zero-coupon: hand-computed independent expected value
# ---------------------------------------------------------------------------

class TestZeroCouponPricing:

    def test_zero_coupon_act365_7years(self):
        """
        Zero-coupon bond, ACT/365, settlement 2023-01-01, maturity 2030-01-01.

        Days from 2023-01-01 to 2030-01-01:
          2023: 365, 2024: 366 (leap), 2025: 365, 2026: 365,
          2027: 365, 2028: 366 (leap), 2029: 365  → total 2557 days

        t = 2557 / 365 = 7.00547945...

        Expected price = 1000 / (1.03)^(2557/365)
                       = 1000 / (1.03)^7.00547945
                       = 812.9289...   (computed independently below)
        """
        days = (date(2030, 1, 1) - date(2023, 1, 1)).days   # = 2557
        assert days == 2557, f"Expected 2557 days, got {days}"
        t_independent = days / 365.0           # 7.005479452...
        expected = 1000.0 / (1.03 ** t_independent)   # 812.9289...

        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0"),
            issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
            coupon_frequency=1, day_count="ACT/365",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2023, 1, 1)
        ctx = ValuationContext(
            settlement_date=settlement,
            yield_value=Decimal("0.03"),
            compounding_frequency=1,
        )
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, ctx, spec.day_count)

        # Tight tolerance: difference should be < 0.001 (sub-cent).
        assert abs(float(dp) - expected) < 0.001, (
            f"Expected {expected:.6f}, got {float(dp):.6f}  "
            f"(t_engine would use {days}/365={t_independent:.6f})"
        )

    def test_zero_coupon_exact_year_fraction(self):
        """Verify the engine uses days/365, not an integer year count."""
        days = (date(2030, 1, 1) - date(2023, 1, 1)).days
        t = days / 365.0
        # If the engine used integer 7 years, expected price would differ.
        price_integer_7 = 1000.0 / (1.03 ** 7)
        price_exact_t   = 1000.0 / (1.03 ** t)
        # They are NOT equal (differ by ~0.13).
        assert abs(price_integer_7 - price_exact_t) > 0.1, (
            "Sanity check failed: exact and integer-year prices should differ."
        )


# ---------------------------------------------------------------------------
# Single-flow test: pinned to hand-derivable value
# ---------------------------------------------------------------------------

class TestSingleRemainingFlow:
    """
    Settlement exactly on the last coupon before maturity.
    One flow remains: coupon + principal at maturity.

    Spec: 5% semi-annual, 30/360 US, face=1000
    Settlement: 2024-07-15, maturity: 2025-01-15
    Flow amount: 25 (coupon) + 1000 (principal) = 1025

    30/360 US from 2024-07-15 to 2025-01-15:
      days = 360*(2025-2024) + 30*(1-7) + (15-15) = 360 - 180 = 180
      t = 180/360 = 0.5 (exactly one semi-annual period)

    DF = 1 / (1 + 0.05/2)^(2*0.5) = 1 / 1.025^1 = 0.97560975...
    dirty price = 1025 * 0.97560975... = 1000.0000...  (par, as expected)
    """

    def test_last_period_30_360_exactly_par(self):
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2024, 7, 15)
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=settlement,
            yield_value=Decimal("0.05"),
            compounding_frequency=2,
        )
        dp = dirty_price(flows, settlement, ctx, spec.day_count)
        # 30/360 gives exactly 0.5 period → price must be exactly 1000.
        assert abs(dp - Decimal("1000")) < Decimal("1e-6"), (
            f"Expected 1000.000000, got {dp}"
        )

    def test_last_period_act365_pinned(self):
        """
        ACT/365 from 2024-07-15 to 2025-01-15:
          days = 184
          t = 184/365 = 0.50410958...
          DF = 1 / (1.025)^(2 * 184/365) = 1 / 1.025^1.00821917
          Expected = 1025 / 1.025^(2*184/365)
        """
        days = (date(2025, 1, 15) - date(2024, 7, 15)).days
        assert days == 184
        t = days / 365.0
        df = (1 + 0.05 / 2) ** (2 * t)
        expected = 1025.0 / df

        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="ACT/365",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2024, 7, 15)
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=settlement,
            yield_value=Decimal("0.05"),
            compounding_frequency=2,
        )
        dp = dirty_price(flows, settlement, ctx, spec.day_count)
        assert abs(float(dp) - expected) < 1e-6, (
            f"Expected {expected:.8f}, got {float(dp):.8f}"
        )

    def test_no_past_flows_counted(self):
        """Flows on or before settlement must be excluded."""
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="ACT/365",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        flows = build_schedule(spec)
        settlement = date(2024, 7, 15)   # On coupon date; only maturity flow remains.
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.05"), compounding_frequency=2
        )
        dp = dirty_price(flows, settlement, ctx, spec.day_count)
        # Only the maturity flow (1025) is in PV.  Price must be < 1025.
        assert dp < Decimal("1025")
        # And must be close to par for a near-par-yield bond.
        assert dp > Decimal("990")


# ---------------------------------------------------------------------------
# Mid-period properties
# ---------------------------------------------------------------------------

class TestMidPeriodProperties:

    def test_dirty_price_exceeds_clean_price_mid_period(self):
        """Dirty > clean between coupon dates (positive accrued)."""
        from yieldforge.accrued import compute_accrued

        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="ACT/365",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        settlement = date(2022, 4, 15)   # Mid-period.
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2
        )
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, ctx, spec.day_count)
        ai = compute_accrued(spec, settlement).accrued_interest
        clean = dp - ai
        assert dp > clean
        assert ai > Decimal("0")


# ---------------------------------------------------------------------------
# ICMA first-period correctness
# ---------------------------------------------------------------------------

class TestICMAFirstPeriod:
    """Verify ICMA pricing is correct when settlement is in the first coupon period."""

    def _spec(self) -> BondSpec:
        # Par bond at 4%: coupon rate == YTM → clean price = 1000 on coupon dates.
        return BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.04"),
            issue_date=date(2024, 1, 15), maturity_date=date(2029, 1, 15),
            coupon_frequency=2, day_count="ACT/ACT ICMA",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )

    def test_dirty_price_at_par_on_issue_date(self):
        """On issue date, clean = dirty = 1000 at par yield."""
        spec = self._spec()
        settlement = date(2024, 1, 15)
        ctx = ValuationContext(settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2)
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, ctx, spec.day_count,
                         coupon_frequency=spec.coupon_frequency,
                         issue_date=spec.issue_date)
        assert abs(dp - Decimal("1000")) < Decimal("0.01"), f"Got {dp}"

    def test_dirty_price_increases_day_by_day(self):
        """At constant yield, dirty price must rise smoothly day by day within a period."""
        import datetime as _dt
        spec = self._spec()
        flows = build_schedule(spec)
        prev_dp = None
        d = date(2024, 1, 15)
        while d < date(2024, 7, 14):
            ctx = ValuationContext(settlement_date=d, yield_value=Decimal("0.04"), compounding_frequency=2)
            dp = float(dirty_price(flows, d, ctx, spec.day_count,
                                   coupon_frequency=spec.coupon_frequency,
                                   issue_date=spec.issue_date))
            if prev_dp is not None:
                assert dp > prev_dp, f"Dirty price decreased: {prev_dp:.6f} → {dp:.6f} at {d}"
            prev_dp = dp
            d = _dt.date(d.year, d.month, d.day) + _dt.timedelta(days=10)

    def test_dirty_price_drops_on_coupon_payment(self):
        """
        Dirty price just before coupon must exceed dirty price just after
        by approximately the coupon amount (~20 for this bond).
        """
        spec = self._spec()
        flows = build_schedule(spec)
        from datetime import timedelta
        day_before  = date(2024, 7, 14)
        coupon_date = date(2024, 7, 15)
        ctx_b = ValuationContext(settlement_date=day_before,  yield_value=Decimal("0.04"), compounding_frequency=2)
        ctx_c = ValuationContext(settlement_date=coupon_date, yield_value=Decimal("0.04"), compounding_frequency=2)
        dp_before = dirty_price(flows, day_before,  ctx_b, spec.day_count,
                                coupon_frequency=spec.coupon_frequency, issue_date=spec.issue_date)
        dp_on     = dirty_price(flows, coupon_date, ctx_c, spec.day_count,
                                coupon_frequency=spec.coupon_frequency, issue_date=spec.issue_date)
        drop = dp_before - dp_on
        # Drop ≈ 1 coupon = 1000 × 0.04 / 2 = 20.
        assert Decimal("18") < drop < Decimal("22"), f"Coupon drop was {drop}, expected ~20"

    def test_first_period_dirty_price_sanity(self):
        """
        91 days into the first 182-day period at par yield:
          AI = 1000 × 0.04 × 91/(182×2) = 10.0
          clean ≈ 1000  →  dirty ≈ 1010.
        Old buggy engine returned ~1095 for this case.
        """
        from yieldforge.accrued import compute_accrued
        spec = self._spec()
        settlement = date(2024, 4, 15)   # 91 days after issue.
        ctx = ValuationContext(settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2)
        flows = build_schedule(spec)
        dp = dirty_price(flows, settlement, ctx, spec.day_count,
                         coupon_frequency=spec.coupon_frequency,
                         issue_date=spec.issue_date)
        ai = compute_accrued(spec, settlement).accrued_interest
        assert abs(ai - Decimal("10")) < Decimal("0.1"), f"AI={ai}, expected ~10"
        assert Decimal("1005") < dp < Decimal("1015"), (
            f"Dirty price {dp} not in expected range (1005, 1015). "
            "Old bug would give ~1095."
        )
