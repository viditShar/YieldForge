"""Tests for ICMA first-coupon stubs (short and long) with hand-computed values.

Reference calculations (all independent of the engine)
-----------------------------------------------------
SHORT STUB: issue 2020-03-01, first coupon 2020-07-15, maturity 2025-07-15,
4% semi-annual, 1000 face.  Regular grid: Jan 15 / Jul 15.

  Reference period = [2020-01-15, 2020-07-15] = 182 days.
  Stub elapsed = (2020-07-15 − 2020-03-01) = 136 days.
  Stub coupon = 20 × 136/182 = 14.9451.
  AI day before coupon = 1000 × 0.04 × 135/(182×2) = 14.8352.
  t at issue = 136/(182×2) = 0.373626.
  Dirty at issue (par yield): (1000 + 14.9451) / 1.02^0.747253 = 1000.037.

LONG STUB: issue 2020-01-01, first coupon 2020-09-15, maturity 2025-09-15,
4% semi-annual, 1000 face.  Regular grid: Mar 15 / Sep 15.

  regular_prev = 2020-03-15.  ref_A = [2019-09-15, 2020-03-15] = 182 days.
  Piece A = (2020-03-15 − 2020-01-01) = 74 days → 74/182 periods.
  Piece B = [2020-03-15, 2020-09-15] = 184 days → 184/184 = 1 period.
  Stub coupon = 20 × (74/182 + 1) = 28.1319.
  t at issue = (74/182 + 1)/2 = 0.703297.
  Dirty at issue = (1000 + 28.1319) / 1.02^1.406593 = 999.889.
  AI day before coupon (2020-09-14):
    piece A full + piece B = 183/184 → AI = 1000 × 0.04 × (74/182 + 183/184)/2 = 28.0232.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

from yieldforge.api import price
from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext


# ---------------------------------------------------------------------------
# Short first coupon
# ---------------------------------------------------------------------------

def _short_stub_spec() -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"), coupon_rate=Decimal("0.04"),
        issue_date=date(2020, 3, 1), maturity_date=date(2025, 7, 15),
        coupon_frequency=2, day_count="ACT/ACT ICMA",
        business_day_convention="UNADJUSTED", calendar="NONE",
        first_coupon_date=date(2020, 7, 15),
    )


class TestShortStubICMA:

    def test_stub_coupon_hand_value(self):
        """Stub coupon = 20 × 136/182 = 14.9451."""
        ctx = ValuationContext(settlement_date=date(2020, 3, 1),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_short_stub_spec(), ctx)
        assert abs(r.cash_flows[0].coupon_amount - Decimal("14.9450549")) < Decimal("0.0001")

    def test_dirty_price_at_issue_hand_value(self):
        """Dirty at issue (par yield) = 1000.037, computed independently."""
        # Independent: (1000 + 14.9450549) / 1.02**(2*136/364)
        expected = (1000 + 20 * 136 / 182) / (1.02 ** (2 * 136 / (182 * 2)))
        ctx = ValuationContext(settlement_date=date(2020, 3, 1),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_short_stub_spec(), ctx)
        assert abs(float(r.dirty_price) - expected) < 0.01, (
            f"Expected {expected:.4f}, got {r.dirty_price}"
        )

    def test_accrued_day_before_first_coupon(self):
        """AI = 1000 × 0.04 × 135/(182×2) = 14.8352."""
        expected = 1000 * 0.04 * 135 / (182 * 2)
        ctx = ValuationContext(settlement_date=date(2020, 7, 14),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_short_stub_spec(), ctx)
        assert abs(float(r.accrued.accrued_interest) - expected) < 0.0001, (
            f"Expected {expected:.4f}, got {r.accrued.accrued_interest}"
        )

    def test_accrued_never_exceeds_stub_coupon(self):
        """The old bug gave AI 19.85 > coupon 14.95."""
        ctx = ValuationContext(settlement_date=date(2020, 7, 14),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_short_stub_spec(), ctx)
        assert r.accrued.accrued_interest < r.cash_flows[0].coupon_amount

    def test_clean_equals_par_plus_stub_adjustment(self):
        """At par yield, clean ≈ par within a small stub-timing adjustment."""
        ctx = ValuationContext(settlement_date=date(2020, 7, 14),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_short_stub_spec(), ctx)
        # Clean should be close to 1000 (par) — within 2.
        assert abs(r.clean_price - Decimal("1000")) < Decimal("2")


# ---------------------------------------------------------------------------
# Long first coupon
# ---------------------------------------------------------------------------

def _long_stub_spec() -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"), coupon_rate=Decimal("0.04"),
        issue_date=date(2020, 1, 1), maturity_date=date(2025, 9, 15),
        coupon_frequency=2, day_count="ACT/ACT ICMA",
        business_day_convention="UNADJUSTED", calendar="NONE",
        first_coupon_date=date(2020, 9, 15),
    )


class TestLongStubICMA:

    def test_stub_coupon_two_piece_hand_value(self):
        """Stub coupon = 20 × (74/182 + 184/184) = 28.1319."""
        expected = 20 * (74 / 182 + 1)
        ctx = ValuationContext(settlement_date=date(2020, 1, 1),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_long_stub_spec(), ctx)
        assert abs(float(r.cash_flows[0].coupon_amount) - expected) < 0.0001, (
            f"Expected {expected:.4f}, got {r.cash_flows[0].coupon_amount}"
        )

    def test_dirty_price_at_issue_hand_value(self):
        """Dirty at issue = (1000 + 28.1319) / 1.02^(2×0.703297) = 999.889."""
        t = (74 / 182 + 1) / 2
        expected = (1000 + 20 * (74 / 182 + 1)) / (1.02 ** (2 * t))
        ctx = ValuationContext(settlement_date=date(2020, 1, 1),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_long_stub_spec(), ctx)
        assert abs(float(r.dirty_price) - expected) < 0.01, (
            f"Expected {expected:.4f}, got {r.dirty_price}"
        )

    def test_accrued_day_before_first_coupon(self):
        """AI = 1000 × 0.04 × (74/182 + 183/184)/2 = 28.0232."""
        expected = 1000 * 0.04 * (74 / 182 + 183 / 184) / 2
        ctx = ValuationContext(settlement_date=date(2020, 9, 14),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_long_stub_spec(), ctx)
        assert abs(float(r.accrued.accrued_interest) - expected) < 0.0001, (
            f"Expected {expected:.4f}, got {r.accrued.accrued_interest}"
        )

    def test_accrued_never_exceeds_stub_coupon(self):
        ctx = ValuationContext(settlement_date=date(2020, 9, 14),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(_long_stub_spec(), ctx)
        assert r.accrued.accrued_interest < r.cash_flows[0].coupon_amount


# ---------------------------------------------------------------------------
# Property test: accrued never exceeds the coupon being paid
# ---------------------------------------------------------------------------

class TestAccruedNeverExceedsCoupon:
    """Across many random (valid, on-grid or stub) bonds and settlements,
    accrued interest at any point in a period must not exceed the coupon
    that will be paid at the end of that period."""

    def test_across_random_bonds(self):
        rng = random.Random(42)   # Deterministic.
        violations = []

        for trial in range(60):
            # Random bond parameters.
            year_i = rng.randint(2018, 2022)
            month_i = rng.randint(1, 12)
            day_i = rng.randint(1, 28)
            issue = date(year_i, month_i, day_i)
            tenor_years = rng.randint(3, 8)
            maturity = issue + timedelta(days=365 * tenor_years)
            coupon_rate = Decimal(str(rng.randint(1, 80) / 10)) / 100   # 0.1%..8%
            freq = rng.choice([1, 2])

            # Derive a first_coupon_date on the regular grid anchored to
            # maturity so issue may be a stub or not.
            from yieldforge.schedule import _generate_raw_dates
            grid_dates = _generate_raw_dates(BondSpec(
                face_value=Decimal("1000"), coupon_rate=coupon_rate,
                issue_date=issue, maturity_date=maturity,
                coupon_frequency=freq, day_count="ACT/ACT ICMA",   # type: ignore[arg-type]
                business_day_convention="UNADJUSTED", calendar="NONE",
            ))
            first_coupon = grid_dates[0]

            spec = BondSpec(
                face_value=Decimal("1000"), coupon_rate=coupon_rate,
                issue_date=issue, maturity_date=maturity,
                coupon_frequency=freq,  # type: ignore[arg-type]
                day_count="ACT/ACT ICMA",
                business_day_convention="UNADJUSTED", calendar="NONE",
                first_coupon_date=first_coupon,   # Always explicit: grid date.
            )

            # Sweep settlements across the first period, 10-day steps.
            step = timedelta(days=10)
            s = issue
            while s < first_coupon:
                ctx = ValuationContext(
                    settlement_date=s,
                    yield_value=Decimal("0.05"),
                    compounding_frequency=freq,
                )
                r = price(spec, ctx)
                ai = r.accrued.accrued_interest
                coupon0 = r.cash_flows[0].coupon_amount
                if ai > coupon0 + Decimal("0.0001"):
                    violations.append(
                        f"trial={trial} issue={issue} settle={s} "
                        f"AI={ai} > coupon={coupon0}"
                    )
                s += step

        assert not violations, (
            f"{len(violations)} accrued>coupon violations:\n" + "\n".join(violations[:10])
        )

    def test_regular_bond_mid_period(self):
        """For a regular bond, AI just before a coupon ≈ the full coupon."""
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.04"),
            issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
            coupon_frequency=2, day_count="ACT/ACT ICMA",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        ctx = ValuationContext(settlement_date=date(2020, 7, 14),
                                yield_value=Decimal("0.04"), compounding_frequency=2)
        r = price(spec, ctx)
        # AI should be just under 20 (one full periodic coupon).
        assert Decimal("19.5") < r.accrued.accrued_interest <= Decimal("20")
