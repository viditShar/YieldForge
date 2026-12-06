"""Tests for the Validator module."""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext
from yieldforge.validator import ValidationFailed, validate, raise_if_invalid


def _base_spec(**overrides) -> BondSpec:
    defaults = dict(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2020, 1, 1),
        maturity_date=date(2025, 1, 1),
        coupon_frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    defaults.update(overrides)
    return BondSpec(**defaults)  # type: ignore[arg-type]


def _base_ctx(**overrides) -> ValuationContext:
    defaults = dict(
        settlement_date=date(2022, 6, 1),
        yield_value=Decimal("0.04"),
        compounding_frequency=2,
    )
    defaults.update(overrides)
    return ValuationContext(**defaults)  # type: ignore[arg-type]


class TestBondSpecValidation:
    def test_valid_spec_no_errors(self):
        errors = validate(_base_spec(), _base_ctx())
        assert errors == []

    def test_negative_face_value(self):
        errors = validate(_base_spec(face_value=Decimal("-1000")), _base_ctx())
        codes = [e.error_code for e in errors]
        assert "FACE_VALUE_NON_POSITIVE" in codes

    def test_zero_face_value(self):
        errors = validate(_base_spec(face_value=Decimal("0")), _base_ctx())
        codes = [e.error_code for e in errors]
        assert "FACE_VALUE_NON_POSITIVE" in codes

    def test_negative_coupon_rate(self):
        errors = validate(_base_spec(coupon_rate=Decimal("-0.01")), _base_ctx())
        codes = [e.error_code for e in errors]
        assert "COUPON_RATE_NEGATIVE" in codes

    def test_zero_coupon_is_valid(self):
        """Zero-coupon bonds are allowed."""
        errors = validate(_base_spec(coupon_rate=Decimal("0")), _base_ctx())
        assert errors == []

    def test_maturity_before_issue(self):
        errors = validate(
            _base_spec(issue_date=date(2025, 1, 1), maturity_date=date(2020, 1, 1)),
            _base_ctx(settlement_date=date(2021, 1, 1)),
        )
        codes = [e.error_code for e in errors]
        assert "MATURITY_NOT_AFTER_ISSUE" in codes

    def test_maturity_equals_issue(self):
        errors = validate(
            _base_spec(issue_date=date(2020, 1, 1), maturity_date=date(2020, 1, 1)),
            _base_ctx(),
        )
        codes = [e.error_code for e in errors]
        assert "MATURITY_NOT_AFTER_ISSUE" in codes

    def test_unknown_day_count(self):
        errors = validate(_base_spec(day_count="ACT/366"), _base_ctx())  # type: ignore[arg-type]
        codes = [e.error_code for e in errors]
        assert "UNKNOWN_DAY_COUNT" in codes

    def test_unknown_calendar(self):
        errors = validate(_base_spec(calendar="BOGUS"), _base_ctx())
        codes = [e.error_code for e in errors]
        assert "UNKNOWN_CALENDAR" in codes


class TestValuationContextValidation:
    def test_yield_too_low(self):
        errors = validate(_base_spec(), _base_ctx(yield_value=Decimal("-0.99")))
        codes = [e.error_code for e in errors]
        assert "YIELD_BELOW_LOWER_BOUND" in codes

    def test_yield_too_high(self):
        errors = validate(_base_spec(), _base_ctx(yield_value=Decimal("3.0")))
        codes = [e.error_code for e in errors]
        assert "YIELD_ABOVE_UPPER_BOUND" in codes

    def test_yield_at_boundary_valid(self):
        errors = validate(_base_spec(), _base_ctx(yield_value=Decimal("2.0")))
        assert errors == []

    def test_negative_compounding_frequency(self):
        errors = validate(_base_spec(), _base_ctx(compounding_frequency=-1))
        codes = [e.error_code for e in errors]
        assert "COMPOUNDING_FREQUENCY_NON_POSITIVE" in codes

    def test_curve_non_increasing_tenors(self):
        ctx = ValuationContext(
            settlement_date=date(2022, 6, 1),
            curve=((5.0, Decimal("0.03")), (2.0, Decimal("0.025"))),
        )
        errors = validate(_base_spec(), ctx)
        codes = [e.error_code for e in errors]
        assert "CURVE_TENORS_NOT_INCREASING" in codes


class TestCrossValidation:
    def test_settlement_after_maturity(self):
        errors = validate(_base_spec(), _base_ctx(settlement_date=date(2030, 1, 1)))
        codes = [e.error_code for e in errors]
        assert "SETTLEMENT_AFTER_MATURITY" in codes

    def test_settlement_before_issue(self):
        errors = validate(_base_spec(), _base_ctx(settlement_date=date(2019, 1, 1)))
        codes = [e.error_code for e in errors]
        assert "SETTLEMENT_BEFORE_ISSUE" in codes

    def test_settlement_on_maturity_is_valid(self):
        errors = validate(_base_spec(), _base_ctx(settlement_date=date(2025, 1, 1)))
        assert errors == []


class TestRaiseIfInvalid:
    def test_raises_on_invalid(self):
        with pytest.raises(ValidationFailed) as exc_info:
            raise_if_invalid(_base_spec(face_value=Decimal("-1")), _base_ctx())
        assert len(exc_info.value.errors) >= 1

    def test_no_raise_on_valid(self):
        raise_if_invalid(_base_spec(), _base_ctx())  # Should not raise.

    def test_multiple_errors_collected(self):
        """All errors are reported, not just the first."""
        with pytest.raises(ValidationFailed) as exc_info:
            raise_if_invalid(
                _base_spec(face_value=Decimal("-1"), coupon_rate=Decimal("-0.01")),
                _base_ctx(),
            )
        assert len(exc_info.value.errors) >= 2
