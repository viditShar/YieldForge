"""Tests for AccruedInterest calculations.

For ACT/ACT ICMA, all expected values are derived independently:
  AI = face × annual_rate × actual_days / (period_days × freq)

This is a year-fraction formula.  For a 4% semi-annual bond:
  - 50% through a 182-day period: AI = 1000 × 0.04 × 91/(182×2) = 10.0
  - 25% through (45.5 days / 182):  AI = 1000 × 0.04 × 91/(182×2) × 0.5 = 5.0
  etc.
"""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.accrued import compute_accrued


def _spec(day_count: str = "ACT/ACT ICMA", freq: int = 2) -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.04"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_frequency=freq,  # type: ignore[arg-type]
        day_count=day_count,
        business_day_convention="UNADJUSTED",
        calendar="NONE",
    )


class TestAccruedInterest:

    def test_settlement_on_coupon_date_zero_accrued(self):
        """Accrued is zero when settlement is exactly on a coupon date."""
        spec = _spec()
        result = compute_accrued(spec, date(2024, 7, 15))
        assert result.accrued_interest == Decimal("0")
        assert result.accrual_fraction == Decimal("0")

    def test_settlement_on_issue_date_zero_accrued(self):
        spec = _spec()
        result = compute_accrued(spec, date(2024, 1, 15))
        assert result.accrued_interest == Decimal("0")

    def test_icma_50pct_through_period(self):
        """
        Semi-annual, 4%, 1000 face.  Jan 15 → Jul 15 2024 = 182 days.
        Settlement at Apr 15 2024 = 91 days in.
        AI = 1000 × 0.04 × 91/(182×2) = 1000 × 0.04 × 0.25 = 10.0
        """
        spec = _spec()
        result = compute_accrued(spec, date(2024, 4, 15))
        days = (date(2024, 4, 15) - date(2024, 1, 15)).days   # = 91
        period_days = (date(2024, 7, 15) - date(2024, 1, 15)).days   # = 182
        expected_ai = Decimal("1000") * Decimal("0.04") * Decimal(days) / (Decimal(period_days) * 2)
        assert abs(result.accrued_interest - expected_ai) < Decimal("0.0001"), (
            f"Expected {expected_ai}, got {result.accrued_interest}"
        )
        assert abs(result.accrued_interest - Decimal("10")) < Decimal("0.001")

    def test_icma_25pct_through_period(self):
        """
        Settlement at approx 25% through the period.
        Jan 15 + 45 days = Mar 1 2024.
        AI = 1000 × 0.04 × 45/(182×2) = 4.945...
        """
        spec = _spec()
        settlement = date(2024, 3, 1)
        days = (settlement - date(2024, 1, 15)).days           # = 46
        period_days = (date(2024, 7, 15) - date(2024, 1, 15)).days  # = 182
        expected = Decimal("1000") * Decimal("0.04") * Decimal(days) / (Decimal(period_days) * 2)
        result = compute_accrued(spec, settlement)
        assert abs(result.accrued_interest - expected) < Decimal("0.0001")

    def test_icma_99pct_through_period(self):
        """
        1 day before coupon (Jul 14 2024).
        days = 182-1 = 181, period = 182.
        AI = 1000 × 0.04 × 181/(182×2) = 19.8901...
        """
        spec = _spec()
        settlement = date(2024, 7, 14)
        days = (settlement - date(2024, 1, 15)).days            # = 181
        period_days = (date(2024, 7, 15) - date(2024, 1, 15)).days  # = 182
        expected = Decimal("1000") * Decimal("0.04") * Decimal(days) / (Decimal(period_days) * 2)
        result = compute_accrued(spec, settlement)
        assert abs(result.accrued_interest - expected) < Decimal("0.0001"), (
            f"Expected {expected:.6f}, got {result.accrued_interest}"
        )
        # Must be less than one full periodic coupon (1000×0.04/2 = 20).
        full_periodic_coupon = Decimal("1000") * Decimal("0.04") / 2
        assert result.accrued_interest < full_periodic_coupon

    def test_accrual_fraction_is_year_fraction(self):
        """
        Accrual fraction must be a year fraction in [0, 1/freq) mid-period.
        For semi-annual: max year fraction per period = 0.5.
        """
        spec = _spec()
        result = compute_accrued(spec, date(2024, 4, 15))
        # Year fraction should be < 0.5 (one semi-annual period) and > 0.
        assert Decimal("0") < result.accrual_fraction < Decimal("0.5"), (
            f"Year fraction {result.accrual_fraction} not in (0, 0.5)"
        )

    def test_settlement_one_day_after_coupon(self):
        """One day of accrual on ACT/365 convention."""
        spec = _spec("ACT/365")
        result = compute_accrued(spec, date(2024, 7, 16))
        assert result.accrued_interest > Decimal("0")
        expected = Decimal("1000") * Decimal("0.04") * (Decimal("1") / Decimal("365"))
        assert abs(result.accrued_interest - expected) < Decimal("0.0001")

    def test_thirty_360_accrued_half_period(self):
        """
        30/360 US: Jan 1 → Apr 1 = 90/360 = 0.25 year.
        AI = 1000 × 0.06 × 0.25 = 15.
        """
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.06"),
            issue_date=date(2022, 1, 1), maturity_date=date(2027, 1, 1),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        result = compute_accrued(spec, date(2022, 4, 1))
        assert abs(result.accrued_interest - Decimal("15")) < Decimal("0.001")

    def test_prev_next_coupon_bracket_set(self):
        spec = _spec()
        result = compute_accrued(spec, date(2024, 4, 15))
        assert result.prev_coupon < date(2024, 4, 15)
        assert result.next_coupon > date(2024, 4, 15)
