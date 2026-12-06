"""Shared pytest fixtures for YieldForge tests.

Each fixture returns a (BondSpec, ValuationContext) pair.  Reference values
are sourced from published textbook examples or cross-verified with standard
bond math formulas.
"""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext


# ---------------------------------------------------------------------------
# US Treasury-style: ACT/ACT ICMA, semi-annual, mid-period
# ---------------------------------------------------------------------------

@pytest.fixture
def us_treasury_5y() -> tuple[BondSpec, ValuationContext]:
    """5-year semi-annual bond, ACT/ACT ICMA, settlement mid-period."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),        # 5 %
        issue_date=date(2020, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    ctx = ValuationContext(
        settlement_date=date(2022, 7, 15),  # Mid-life, on coupon date.
        yield_value=Decimal("0.04"),         # 4 % YTM
        compounding_frequency=2,
        quote_type="CLEAN",
    )
    return spec, ctx


@pytest.fixture
def us_treasury_5y_mid_coupon() -> tuple[BondSpec, ValuationContext]:
    """Same bond but settlement between coupon dates."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2020, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_frequency=2,
        day_count="ACT/ACT ICMA",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    ctx = ValuationContext(
        settlement_date=date(2022, 4, 15),  # Between Jan 15 and Jul 15.
        yield_value=Decimal("0.04"),
        compounding_frequency=2,
        quote_type="CLEAN",
    )
    return spec, ctx


# ---------------------------------------------------------------------------
# German Bund-style: ACT/ACT ICMA, annual
# ---------------------------------------------------------------------------

@pytest.fixture
def bund_annual() -> tuple[BondSpec, ValuationContext]:
    """10-year annual Bund-style bond, ACT/ACT ICMA."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.02"),        # 2 %
        issue_date=date(2015, 6, 15),
        maturity_date=date(2025, 6, 15),
        coupon_frequency=1,
        day_count="ACT/ACT ICMA",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    ctx = ValuationContext(
        settlement_date=date(2022, 9, 15),
        yield_value=Decimal("0.015"),       # 1.5 % YTM
        compounding_frequency=1,
        quote_type="CLEAN",
    )
    return spec, ctx


# ---------------------------------------------------------------------------
# Corporate 30/360 US, semi-annual
# ---------------------------------------------------------------------------

@pytest.fixture
def corp_30_360() -> tuple[BondSpec, ValuationContext]:
    """Corporate bond, 30/360 US day count, semi-annual."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),        # 6 %
        issue_date=date(2018, 3, 1),
        maturity_date=date(2028, 3, 1),
        coupon_frequency=2,
        day_count="30/360 US",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    ctx = ValuationContext(
        settlement_date=date(2023, 9, 1),
        yield_value=Decimal("0.055"),       # 5.5 % YTM
        compounding_frequency=2,
        quote_type="CLEAN",
    )
    return spec, ctx


# ---------------------------------------------------------------------------
# ACT/365 Fixed, annual
# ---------------------------------------------------------------------------

@pytest.fixture
def gbp_act365() -> tuple[BondSpec, ValuationContext]:
    """GBP-style bond, ACT/365 Fixed, annual."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.045"),       # 4.5 %
        issue_date=date(2019, 9, 15),
        maturity_date=date(2029, 9, 15),
        coupon_frequency=1,
        day_count="ACT/365",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    ctx = ValuationContext(
        settlement_date=date(2023, 3, 15),
        yield_value=Decimal("0.04"),
        compounding_frequency=1,
        quote_type="CLEAN",
    )
    return spec, ctx


# ---------------------------------------------------------------------------
# Zero-coupon bond
# ---------------------------------------------------------------------------

@pytest.fixture
def zero_coupon() -> tuple[BondSpec, ValuationContext]:
    """Zero-coupon bond, ACT/360, 10-year."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        issue_date=date(2020, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_frequency=1,
        day_count="ACT/360",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
    )
    ctx = ValuationContext(
        settlement_date=date(2023, 1, 1),
        yield_value=Decimal("0.03"),
        compounding_frequency=1,
        quote_type="DIRTY",
    )
    return spec, ctx


# ---------------------------------------------------------------------------
# Short first stub bond
# ---------------------------------------------------------------------------

@pytest.fixture
def short_first_stub() -> tuple[BondSpec, ValuationContext]:
    """Bond with a short first coupon (stub), semi-annual, 30/360 US."""
    spec = BondSpec(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2022, 2, 15),       # Issued mid-period.
        maturity_date=date(2027, 6, 15),
        coupon_frequency=2,
        day_count="30/360 US",
        business_day_convention="MODIFIED_FOLLOWING",
        calendar="NONE",
        first_coupon_date=date(2022, 6, 15),  # Short stub: ~4 months instead of 6.
    )
    ctx = ValuationContext(
        settlement_date=date(2022, 4, 1),
        yield_value=Decimal("0.05"),
        compounding_frequency=2,
        quote_type="CLEAN",
    )
    return spec, ctx
