"""Tests for day-count fraction calculations.

Reference values are computed from first principles or cross-checked against
published ISDA/ICMA definitions.
"""

from __future__ import annotations

import pytest
from datetime import date
from decimal import Decimal

from yieldforge.conventions.day_count import day_count_fraction, supported_conventions


# ---------------------------------------------------------------------------
# ACT/ACT ICMA
# ---------------------------------------------------------------------------

class TestActActICMA:
    def test_full_semi_annual_period(self):
        """A full 6-month semi-annual period: DCF = 1/(2) = 0.5 years."""
        start = date(2022, 1, 15)
        end   = date(2022, 7, 15)
        dcf = day_count_fraction("ACT/ACT ICMA", start, end,
                                 ref_start=start, ref_end=end, freq=2)
        assert dcf == Decimal("0.5")

    def test_half_period_semi_annual(self):
        """90 days into a 181-day semi-annual period: 90/(181×2) years."""
        start  = date(2022, 1, 15)
        end    = date(2022, 4, 15)   # 90 days from Jan 15.
        ref_e  = date(2022, 7, 15)   # Full period end.
        dcf = day_count_fraction("ACT/ACT ICMA", start, end,
                                 ref_start=start, ref_end=ref_e, freq=2)
        expected = Decimal(90) / (Decimal(181) * 2)
        assert abs(dcf - expected) < Decimal("1e-15")

    def test_full_annual_period(self):
        """A full annual period: DCF = 365/(365×1) = 1.0 year."""
        start = date(2022, 6, 15)
        end   = date(2023, 6, 15)
        dcf = day_count_fraction("ACT/ACT ICMA", start, end,
                                 ref_start=start, ref_end=end, freq=1)
        assert dcf == Decimal("1")

    def test_requires_ref_dates(self):
        with pytest.raises(ValueError, match="ref_start"):
            day_count_fraction("ACT/ACT ICMA", date(2022, 1, 1), date(2022, 7, 1), freq=2)

    def test_requires_freq(self):
        with pytest.raises(ValueError, match="freq"):
            day_count_fraction("ACT/ACT ICMA", date(2022, 1, 1), date(2022, 7, 1),
                               ref_start=date(2022, 1, 1), ref_end=date(2022, 7, 1))

    def test_zero_days(self):
        d = date(2022, 6, 15)
        dcf = day_count_fraction("ACT/ACT ICMA", d, d,
                                 ref_start=date(2022, 1, 15), ref_end=date(2022, 7, 15), freq=2)
        assert dcf == Decimal("0")

    def test_accrued_mid_period_semi_annual(self):
        """
        Hand check: 4% semi-annual, 1000 face, 91/182 days into period.
        AI = 1000 × 0.04 × 91/(182×2) = 1000 × 0.04 × 0.25 = 10.0
        """
        dcf = day_count_fraction(
            "ACT/ACT ICMA",
            start=date(2024, 1, 15), end=date(2024, 4, 15),
            ref_start=date(2024, 1, 15), ref_end=date(2024, 7, 15),
            freq=2,
        )
        # 91 days / (182 × 2) = 0.25 years
        assert abs(dcf - Decimal("91") / (Decimal("182") * 2)) < Decimal("1e-15")
        ai = Decimal("1000") * Decimal("0.04") * dcf
        assert abs(ai - Decimal("10")) < Decimal("0.001")


# ---------------------------------------------------------------------------
# ACT/360
# ---------------------------------------------------------------------------

class TestAct360:
    def test_30_days(self):
        start = date(2022, 1, 1)
        end   = date(2022, 1, 31)
        dcf = day_count_fraction("ACT/360", start, end)
        assert dcf == Decimal("30") / Decimal("360")

    def test_one_year_leap(self):
        """2020 was a leap year: 366 actual days → 366/360."""
        start = date(2020, 1, 1)
        end   = date(2021, 1, 1)
        dcf = day_count_fraction("ACT/360", start, end)
        assert dcf == Decimal("366") / Decimal("360")


# ---------------------------------------------------------------------------
# ACT/365 Fixed
# ---------------------------------------------------------------------------

class TestAct365:
    def test_one_year_leap(self):
        """366 actual days / 365 fixed year."""
        start = date(2020, 1, 1)
        end   = date(2021, 1, 1)
        dcf = day_count_fraction("ACT/365", start, end)
        assert dcf == Decimal("366") / Decimal("365")

    def test_90_days(self):
        start = date(2022, 1, 1)
        end   = date(2022, 4, 1)   # 89 days (Jan 31 + 28 + 31 - 1 = 89)
        actual = (end - start).days
        dcf = day_count_fraction("ACT/365", start, end)
        assert dcf == Decimal(actual) / Decimal("365")


# ---------------------------------------------------------------------------
# 30/360 US
# ---------------------------------------------------------------------------

class TestThirty360US:
    def test_full_year_no_31(self):
        """Jan 1 → Jan 1 next year = 360/360 = 1.0."""
        dcf = day_count_fraction("30/360 US", date(2022, 1, 1), date(2023, 1, 1))
        assert dcf == Decimal("1")

    def test_start_31st(self):
        """D1=31 is adjusted to 30."""
        dcf = day_count_fraction("30/360 US", date(2022, 1, 31), date(2022, 3, 31))
        # D1 → 30, D2=31 and D1=30 → D2=30.
        # days = 360*(0) + 30*(2) + 0 = 60 → 60/360
        assert dcf == Decimal("60") / Decimal("360")

    def test_end_31st_start_not_30(self):
        """D2=31, D1!=30: D2 stays 31."""
        # start = Jan 15, end = Mar 31
        # D1=15, D2=31 (D1 !=30 so D2 stays 31)
        # days = 30*(3-1) + (31-15) = 60 + 16 = 76
        dcf = day_count_fraction("30/360 US", date(2022, 1, 15), date(2022, 3, 31))
        assert dcf == Decimal("76") / Decimal("360")

    def test_feb_end_of_month(self):
        """Feb 28 → Feb 28 (not adjusted in US convention)."""
        dcf = day_count_fraction("30/360 US", date(2022, 2, 1), date(2022, 2, 28))
        # days = 30*(0) + (28-1) = 27
        assert dcf == Decimal("27") / Decimal("360")


# ---------------------------------------------------------------------------
# 30E/360
# ---------------------------------------------------------------------------

class TestThirty360E:
    def test_both_31st(self):
        """Both start and end on the 31st → both adjusted to 30."""
        dcf = day_count_fraction("30E/360", date(2022, 1, 31), date(2022, 3, 31))
        # D1=30, D2=30: days = 30*2 + 0 = 60
        assert dcf == Decimal("60") / Decimal("360")

    def test_end_31_unconditional(self):
        """In 30E/360, D2=31 is always adjusted to 30 (unlike 30/360 US)."""
        # start = Jan 15, end = Mar 31
        # D1=15, D2 → 30
        # days = 30*2 + (30-15) = 60+15 = 75
        dcf = day_count_fraction("30E/360", date(2022, 1, 15), date(2022, 3, 31))
        assert dcf == Decimal("75") / Decimal("360")


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

class TestErrors:
    def test_unknown_convention(self):
        with pytest.raises(ValueError, match="Unknown day-count"):
            day_count_fraction("ACT/366", date(2022, 1, 1), date(2022, 7, 1))

    def test_end_before_start(self):
        with pytest.raises(ValueError, match="must be >="):
            day_count_fraction("ACT/365", date(2022, 7, 1), date(2022, 1, 1))

    def test_supported_conventions_list(self):
        convs = supported_conventions()
        assert "ACT/ACT ICMA" in convs
        assert "ACT/360" in convs
        assert "30/360 US" in convs
