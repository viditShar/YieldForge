"""Tests for ScheduleBuilder and prev_next_coupon.

Covers
------
* Regular semi-annual and annual schedules.
* Explicit short first stub (first_coupon_date < one full period).
* Explicit long first stub (first_coupon_date > one full period).
* Implicit stub (issue_date off the back-generated grid, no first_coupon_date).
* Zero-coupon schedule.
* CouponBracket edge cases.
"""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.schedule import build_schedule, prev_next_coupon


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def _semi(
    issue: date = date(2020, 1, 15),
    maturity: date = date(2025, 1, 15),
    coupon: str = "0.05",
    first_coupon: date | None = None,
) -> BondSpec:
    return BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon),
        issue_date=issue,
        maturity_date=maturity,
        coupon_frequency=2,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="NONE",
        first_coupon_date=first_coupon,
    )


# ---------------------------------------------------------------------------
# Regular schedule
# ---------------------------------------------------------------------------

class TestRegularSchedule:

    def test_flow_count_5y_semi(self):
        """5-year semi-annual: 10 coupon flows."""
        flows = build_schedule(_semi())
        assert len(flows) == 10

    def test_flow_count_10y_annual(self):
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.03"),
            issue_date=date(2015, 6, 15), maturity_date=date(2025, 6, 15),
            coupon_frequency=1, day_count="ACT/ACT ICMA",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        flows = build_schedule(spec)
        assert len(flows) == 10

    def test_last_flow_carries_principal(self):
        flows = build_schedule(_semi())
        assert flows[-1].principal_amount == Decimal("1000")
        assert flows[-1].payment_date == date(2025, 1, 15)

    def test_intermediate_flows_no_principal(self):
        flows = build_schedule(_semi())
        for cf in flows[:-1]:
            assert cf.principal_amount == Decimal(0)

    def test_full_coupon_amounts_30_360(self):
        """5% semi-annual on 1000 face = 25.0000000 per period."""
        flows = build_schedule(_semi())
        expected = Decimal("25.0000000")
        for cf in flows:   # All regular, no stub.
            assert abs(cf.coupon_amount - expected) < Decimal("0.0000001")

    def test_total_amount_property(self):
        flows = build_schedule(_semi())
        for cf in flows:
            assert cf.total_amount == cf.coupon_amount + cf.principal_amount

    def test_flows_sorted_ascending(self):
        flows = build_schedule(_semi())
        dates = [cf.payment_date for cf in flows]
        assert dates == sorted(dates)


# ---------------------------------------------------------------------------
# Explicit short first stub
# ---------------------------------------------------------------------------

class TestShortFirstStub:
    """Issue 2022-02-15, first coupon 2022-06-15 (≈4 months), maturity 2027-06-15.
    Full semi-annual period would be 6 months.  Stub is shorter → coupon < full.
    """

    def _stub_spec(self) -> BondSpec:
        return _semi(
            issue=date(2022, 2, 15),
            maturity=date(2027, 6, 15),
            first_coupon=date(2022, 6, 15),
        )

    def test_first_coupon_less_than_full(self):
        full = Decimal("1000") * Decimal("0.05") / 2
        flows = build_schedule(self._stub_spec())
        assert flows[0].coupon_amount < full

    def test_subsequent_coupons_are_full(self):
        full = Decimal("25.0000000")
        flows = build_schedule(self._stub_spec())
        for cf in flows[1:]:
            if cf.payment_date < date(2027, 6, 15):
                assert abs(cf.coupon_amount - full) < Decimal("0.0000001")

    def test_no_duplicate_payment_dates(self):
        flows = build_schedule(self._stub_spec())
        dates = [cf.payment_date for cf in flows]
        assert len(dates) == len(set(dates)), "Duplicate payment dates found."

    def test_first_coupon_date_is_payment_date(self):
        flows = build_schedule(self._stub_spec())
        assert flows[0].payment_date == date(2022, 6, 15)


# ---------------------------------------------------------------------------
# Explicit long first stub
# ---------------------------------------------------------------------------

class TestLongFirstStub:
    """Issue 2022-01-01, first coupon 2022-09-15 (≈8.5 months), maturity 2027-03-15.
    Full semi-annual period is 6 months.  Long stub → coupon > full.
    """

    def _long_spec(self) -> BondSpec:
        return _semi(
            issue=date(2022, 1, 1),
            maturity=date(2027, 3, 15),
            first_coupon=date(2022, 9, 15),
        )

    def test_first_coupon_greater_than_full(self):
        full = Decimal("1000") * Decimal("0.05") / 2
        flows = build_schedule(self._long_spec())
        assert flows[0].coupon_amount > full

    def test_no_duplicate_payment_dates(self):
        flows = build_schedule(self._long_spec())
        dates = [cf.payment_date for cf in flows]
        assert len(dates) == len(set(dates)), "Duplicate payment dates found."

    def test_subsequent_coupons_are_full(self):
        full = Decimal("25.0000000")
        flows = build_schedule(self._long_spec())
        for cf in flows[1:-1]:
            assert abs(cf.coupon_amount - full) < Decimal("0.0000001")


# ---------------------------------------------------------------------------
# Implicit stub (issue date off-grid, no first_coupon_date)
# ---------------------------------------------------------------------------

class TestImplicitStub:
    """Issue 2022-02-15, maturity 2027-06-15, no first_coupon_date.
    Back-generated grid: Jun 15 / Dec 15.  First grid date = Jun 15 2022.
    Issue is 4 months before that → implicit short first accrual period.
    Schedule must have no duplicate dates and all coupons ≥ 0.
    """

    def _implicit_spec(self) -> BondSpec:
        return _semi(issue=date(2022, 2, 15), maturity=date(2027, 6, 15))

    def test_no_duplicate_dates(self):
        flows = build_schedule(self._implicit_spec())
        dates = [cf.payment_date for cf in flows]
        assert len(dates) == len(set(dates))

    def test_all_coupons_positive(self):
        flows = build_schedule(self._implicit_spec())
        for cf in flows:
            assert cf.coupon_amount >= Decimal(0)

    def test_first_payment_on_first_grid_date(self):
        """First flow lands on the first back-generated date (Jun 15 2022)."""
        flows = build_schedule(self._implicit_spec())
        assert flows[0].payment_date == date(2022, 6, 15)

    def test_accrual_bracket_starts_at_issue(self):
        """For the implicit stub, prev_coupon in the bracket should be issue_date."""
        spec = self._implicit_spec()
        # Settlement mid-way between issue and first coupon.
        bracket = prev_next_coupon(spec, date(2022, 4, 1))
        assert bracket.prev_coupon == spec.issue_date


# ---------------------------------------------------------------------------
# Zero-coupon schedule
# ---------------------------------------------------------------------------

class TestZeroCouponSchedule:

    def test_all_coupon_amounts_zero(self):
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0"),
            issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
            coupon_frequency=1, day_count="ACT/360",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        flows = build_schedule(spec)
        for cf in flows:
            assert cf.coupon_amount == Decimal(0)

    def test_last_flow_has_principal(self):
        spec = BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0"),
            issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
            coupon_frequency=1, day_count="ACT/360",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )
        flows = build_schedule(spec)
        assert flows[-1].principal_amount == Decimal("1000")


# ---------------------------------------------------------------------------
# CouponBracket (prev_next_coupon)
# ---------------------------------------------------------------------------

class TestPrevNextCoupon:

    def test_settlement_mid_period(self):
        spec = _semi()
        bracket = prev_next_coupon(spec, date(2022, 4, 15))
        assert bracket.prev_coupon <= date(2022, 4, 15)
        assert bracket.next_coupon > date(2022, 4, 15)

    def test_settlement_on_coupon_date_prev_equals_settlement(self):
        """When settlement falls on a coupon date, prev == settlement."""
        spec = _semi()
        settlement = date(2022, 7, 15)
        bracket = prev_next_coupon(spec, settlement)
        assert bracket.prev_coupon == settlement

    def test_settlement_on_maturity(self):
        spec = _semi()
        bracket = prev_next_coupon(spec, date(2025, 1, 15))
        assert bracket.next_coupon == date(2025, 1, 15)

    def test_settlement_outside_life_raises(self):
        spec = _semi()
        with pytest.raises(ValueError):
            prev_next_coupon(spec, date(2030, 1, 1))

    def test_settlement_before_issue_raises(self):
        spec = _semi()
        with pytest.raises(ValueError):
            prev_next_coupon(spec, date(2019, 1, 1))
