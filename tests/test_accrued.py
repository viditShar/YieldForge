"""Tests for AccruedInterest calculations."""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.accrued import compute_accrued


def _spec(day_count: str = "ACT/ACT ICMA", freq: int = 2) -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2020, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_frequency=freq,  # type: ignore[arg-type]
        day_count=day_count,
        business_day_convention="UNADJUSTED",
        calendar="NONE",
    )


class TestAccruedInterest:
    def test_settlement_on_coupon_date_zero_accrued(self):
        """Accrued interest is zero when settlement is exactly on a coupon date."""
        spec = _spec()
        result = compute_accrued(spec, date(2022, 7, 15))
        assert result.accrued_interest == Decimal("0")
        assert result.accrual_fraction == Decimal("0")

    def test_settlement_on_issue_date_zero_accrued(self):
        """Issue date is the synthetic first coupon reference; accrued = 0."""
        spec = _spec()
        result = compute_accrued(spec, date(2020, 1, 15))
        assert result.accrued_interest == Decimal("0")

    def test_settlement_one_day_after_coupon(self):
        """One day of accrual should be very small but > 0."""
        spec = _spec("ACT/365")
        result = compute_accrued(spec, date(2022, 7, 16))
        assert result.accrued_interest > Decimal("0")
        # 1 day accrual: 1000 * 0.05 * (1/365) ≈ 0.1370
        expected = Decimal("1000") * Decimal("0.05") * (Decimal("1") / Decimal("365"))
        assert abs(result.accrued_interest - expected) < Decimal("0.0001")

    def test_accrual_fraction_range(self):
        """Accrual fraction should be in [0, 1) for any mid-period settlement."""
        spec = _spec()
        result = compute_accrued(spec, date(2022, 4, 15))
        assert Decimal("0") <= result.accrual_fraction < Decimal("1")

    def test_thirty_360_accrued(self):
        """30/360 accrual: 90 days into a 180-day period = exactly 0.5."""
        spec = BondSpec(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            issue_date=date(2022, 1, 1),
            maturity_date=date(2027, 1, 1),
            coupon_frequency=2,
            day_count="30/360 US",
            business_day_convention="UNADJUSTED",
            calendar="NONE",
        )
        # Settlement April 1 = 90 days (30/360) into Jan 1 → Jul 1 period.
        result = compute_accrued(spec, date(2022, 4, 1))
        # DCF(Jan 1, Apr 1) under 30/360 US: 90/360 = 0.25 of a year.
        # AI = 1000 * 0.06 * 0.25 = 15
        assert abs(result.accrued_interest - Decimal("15")) < Decimal("0.001")

    def test_prev_next_coupon_bracket_set(self):
        spec = _spec()
        result = compute_accrued(spec, date(2022, 4, 15))
        assert result.prev_coupon < date(2022, 4, 15)
        assert result.next_coupon > date(2022, 4, 15)
