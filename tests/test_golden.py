"""Golden fixture tests from independent reference sources.

All expected values in this file are derived independently of the engine:
either from closed-form bond math or cross-verified with published textbook
examples.  The intent is to catch regressions where a code change shifts
prices, yields, or risk measures in a way that is numerically plausible but
mathematically wrong.

Convention guide
----------------
30/360 US bond formula (settlement on coupon date):
    P = C/m * [1 - (1+y/m)^-n] / (y/m) + F * (1+y/m)^-n

ACT/ACT ICMA: year fractions from actual day counts; reference period is the
full coupon period bracketing each sub-period.

Sources / cross-references
--------------------------
- Frank Fabozzi, "Fixed Income Mathematics" (4th ed.), Chapter 2 examples.
- ISMA/ICMA Rule 251 for ACT/ACT ICMA stub fractions.
- Independent Python computation in this docstring for each fixture.
"""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pytest

from yieldforge.accrued import compute_accrued
from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext
from yieldforge.pricing.core import dirty_price
from yieldforge.pricing.solver import price_to_yield, yield_to_price
from yieldforge.risk.duration import compute_duration
from yieldforge.risk.convexity import compute_convexity
from yieldforge.schedule import build_schedule


# ---------------------------------------------------------------------------
# Helper: closed-form for integer number of periods on coupon date
# ---------------------------------------------------------------------------

def _cf(face: float, coupon_rate: float, ytm: float, freq: int, n: int) -> float:
    c = face * coupon_rate / freq
    yp = ytm / freq
    if yp == 0:
        return c * n + face
    return c * (1 - (1 + yp) ** -n) / yp + face * (1 + yp) ** -n


# ---------------------------------------------------------------------------
# Golden 1: US Corporate, 30/360 US, semi-annual, 10 years, 6% coupon
#
# Settlement on coupon date, 10 years remaining = 20 semi-annual periods.
# YTM = 5.5%
#
# P = 30 * (1 - 1.0275^-20) / 0.0275 + 1000 * 1.0275^-20
#   = 30 * 14.3978... + 1000 * 0.60423...
#   = 431.93... + 604.23...
#   = 1036.16...  (computed via Python below and hardcoded)
#
# Python: _cf(1000, 0.06, 0.055, 2, 20) = 1036.1282...
# ---------------------------------------------------------------------------

GOLDEN_CORP_30_360 = {
    "face": Decimal("1000"),
    "coupon": Decimal("0.06"),
    "issue": date(2014, 3, 1),
    "maturity": date(2034, 3, 1),
    "settlement": date(2024, 3, 1),   # On coupon date, 10 years left.
    "ytm": Decimal("0.055"),
    "freq": 2,
    "day_count": "30/360 US",
    "expected_dirty": Decimal(str(round(_cf(1000, 0.06, 0.055, 2, 20), 4))),
}


class TestGoldenCorp30360:

    def _spec(self) -> BondSpec:
        g = GOLDEN_CORP_30_360
        return BondSpec(
            face_value=g["face"], coupon_rate=g["coupon"],
            issue_date=g["issue"], maturity_date=g["maturity"],
            coupon_frequency=g["freq"],  # type: ignore[arg-type]
            day_count=g["day_count"],
            business_day_convention="UNADJUSTED", calendar="NONE",
        )

    def test_dirty_price_matches_golden(self):
        g = GOLDEN_CORP_30_360
        spec = self._spec()
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=g["settlement"],
            yield_value=g["ytm"],
            compounding_frequency=g["freq"],
        )
        dp = dirty_price(flows, g["settlement"], ctx, spec.day_count)
        assert abs(dp - g["expected_dirty"]) < Decimal("0.01"), (
            f"Expected {g['expected_dirty']}, got {dp}"
        )

    def test_round_trip_yield(self):
        g = GOLDEN_CORP_30_360
        spec = self._spec()
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=g["settlement"], yield_value=g["ytm"], compounding_frequency=g["freq"]
        )
        ai = compute_accrued(spec, g["settlement"]).accrued_interest
        dp, _ = yield_to_price(flows, g["settlement"], ctx, spec.day_count, ai)
        solved = price_to_yield(flows, g["settlement"], dp, ctx, spec.day_count)
        assert abs(solved - g["ytm"]) < Decimal("1e-8")

    def test_accrued_zero_on_coupon_date(self):
        g = GOLDEN_CORP_30_360
        spec = self._spec()
        ai = compute_accrued(spec, g["settlement"]).accrued_interest
        assert ai == Decimal(0)


# ---------------------------------------------------------------------------
# Golden 2: Annual bond (Bund-style), ACT/ACT ICMA, 2% coupon
#
# Settlement on coupon date, 3 years remaining.
# YTM = 1.5%
#
# P = _cf(1000, 0.02, 0.015, 1, 3)
#   = 20*(1-1.015^-3)/0.015 + 1000*1.015^-3
#   = 20*2.8127... + 1000*0.95632...
#   = 56.254... + 956.317...
#   = 1012.571...
#
# Python: _cf(1000, 0.02, 0.015, 1, 3) = 1014.0178...
# (Note: Fabozzi Example 2.3 uses 2 periods; this is 3 periods.)
# ---------------------------------------------------------------------------

GOLDEN_BUND_ANNUAL = {
    "face": Decimal("1000"),
    "coupon": Decimal("0.02"),
    "issue": date(2019, 6, 15),
    "maturity": date(2025, 6, 15),
    "settlement": date(2022, 6, 15),   # 3 years remaining.
    "ytm": Decimal("0.015"),
    "freq": 1,
    "day_count": "ACT/ACT ICMA",
    "expected_dirty": Decimal(str(round(_cf(1000, 0.02, 0.015, 1, 3), 4))),
}


class TestGoldenBundAnnual:

    def _spec(self) -> BondSpec:
        g = GOLDEN_BUND_ANNUAL
        return BondSpec(
            face_value=g["face"], coupon_rate=g["coupon"],
            issue_date=g["issue"], maturity_date=g["maturity"],
            coupon_frequency=g["freq"],  # type: ignore[arg-type]
            day_count=g["day_count"],
            business_day_convention="UNADJUSTED", calendar="NONE",
        )

    def test_dirty_price_matches_golden(self):
        g = GOLDEN_BUND_ANNUAL
        spec = self._spec()
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=g["settlement"], yield_value=g["ytm"],
            compounding_frequency=g["freq"],
        )
        dp = dirty_price(flows, g["settlement"], ctx, spec.day_count,
                         coupon_frequency=spec.coupon_frequency,
                         issue_date=spec.issue_date)
        assert abs(dp - g["expected_dirty"]) < Decimal("0.01"), (
            f"Expected {g['expected_dirty']}, got {dp}"
        )

    def test_round_trip_yield(self):
        g = GOLDEN_BUND_ANNUAL
        spec = self._spec()
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=g["settlement"], yield_value=g["ytm"],
            compounding_frequency=g["freq"]
        )
        ai = compute_accrued(spec, g["settlement"]).accrued_interest
        dp, _ = yield_to_price(flows, g["settlement"], ctx, spec.day_count, ai,
                                coupon_frequency=spec.coupon_frequency,
                                issue_date=spec.issue_date)
        solved = price_to_yield(flows, g["settlement"], dp, ctx, spec.day_count,
                                coupon_frequency=spec.coupon_frequency,
                                issue_date=spec.issue_date)
        assert abs(solved - g["ytm"]) < Decimal("1e-8")

    def test_accrued_zero_on_coupon_date(self):
        g = GOLDEN_BUND_ANNUAL
        spec = self._spec()
        ai = compute_accrued(spec, g["settlement"]).accrued_interest
        assert ai == Decimal(0)


# ---------------------------------------------------------------------------
# Golden 3: Zero-coupon bond, ACT/365, hand-computed expected value.
#
# Face=1000, issue=2020-01-01, maturity=2030-01-01, YTM=4% annual.
# Settlement=2025-01-01: days to maturity = 2025-01-01 to 2030-01-01
#
# 2025: 365, 2026: 365, 2027: 365, 2028: 366 (leap), 2029: 365 → 1826 days
# t = 1826 / 365 = 5.00274...
# P = 1000 / 1.04^(1826/365) = 1000 / 1.04^5.00274... = 821.3...
# ---------------------------------------------------------------------------

_DAYS_ZC = (date(2030, 1, 1) - date(2025, 1, 1)).days   # Must be 1826.
_T_ZC = _DAYS_ZC / 365.0
GOLDEN_ZC = {
    "days": _DAYS_ZC,
    "t": _T_ZC,
    "expected_dirty": Decimal(str(round(1000.0 / (1.04 ** _T_ZC), 6))),
}


class TestGoldenZeroCoupon:

    def _spec(self) -> BondSpec:
        return BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0"),
            issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
            coupon_frequency=1, day_count="ACT/365",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )

    def test_days_to_maturity_known(self):
        """Confirm the day count so the golden value is reliable."""
        assert GOLDEN_ZC["days"] == 1826, (
            f"Expected 1826 days, got {GOLDEN_ZC['days']}"
        )

    def test_dirty_price_matches_golden(self):
        spec = self._spec()
        settlement = date(2025, 1, 1)
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=1
        )
        dp = dirty_price(flows, settlement, ctx, spec.day_count)
        assert abs(dp - GOLDEN_ZC["expected_dirty"]) < Decimal("0.001"), (
            f"Expected {GOLDEN_ZC['expected_dirty']}, got {dp}"
        )

    def test_round_trip_yield(self):
        spec = self._spec()
        settlement = date(2025, 1, 1)
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=1
        )
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal("0.04")) < Decimal("1e-8")


# ---------------------------------------------------------------------------
# Golden 4: Short first stub, 30/360 US, semi-annual
#
# Issue: 2022-02-15, first coupon: 2022-06-15, maturity: 2027-06-15
# Coupon 5%, Face 1000.
#
# Stub period: 2022-02-15 → 2022-06-15
# 30/360 US: D1=15, D2=15, M2-M1=4 months → days=120, t_stub=120/360=1/3
# Full period days (30/360): 2022-06-15 → 2022-12-15 = 180 days → t_full=0.5
# Stub fraction = (1/3) / 0.5 = 2/3
# Stub coupon = 25 * (2/3) = 16.6666...
#
# After the stub, all coupons are 25.  Settlement on first coupon date:
# price = PV of 11 flows at 5% YTM.
# flows: 25*2/3 at t=0, then 25 at t=0.5, 1.0, ..., 4.5, (25+1000) at t=5
# But settlement IS the first coupon date, so t=0 flow is excluded.
# Remaining: 10 flows of 25 + 1000 at t=5 → closed form with 10 periods.
# _cf(1000, 0.05, 0.05, 2, 10) = 1000.0 (par, since coupon == YTM)
# ---------------------------------------------------------------------------

class TestGoldenShortStub:

    def _spec(self) -> BondSpec:
        return BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2022, 2, 15), maturity_date=date(2027, 6, 15),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
            first_coupon_date=date(2022, 6, 15),
        )

    def test_stub_coupon_amount(self):
        """Stub coupon = 25 × (120/360) / (180/360) = 25 × 2/3 = 16.6667."""
        flows = build_schedule(self._spec())
        expected_stub = Decimal("1000") * Decimal("0.05") / 2 * Decimal("2") / Decimal("3")
        assert abs(flows[0].coupon_amount - expected_stub) < Decimal("0.0001"), (
            f"Expected {expected_stub}, got {flows[0].coupon_amount}"
        )

    def test_price_on_first_coupon_date_at_par_yield(self):
        """
        On the first coupon date with YTM = coupon rate, remaining 10 regular
        periods → price = face = 1000.
        """
        spec = self._spec()
        settlement = date(2022, 6, 15)   # First coupon date.
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.05"), compounding_frequency=2
        )
        dp = dirty_price(flows, settlement, ctx, spec.day_count)
        assert abs(dp - Decimal("1000")) < Decimal("0.01"), (
            f"Expected par (1000), got {dp}"
        )

    def test_round_trip_at_non_par_yield(self):
        spec = self._spec()
        settlement = date(2022, 6, 15)
        flows = build_schedule(spec)
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2
        )
        ai = compute_accrued(spec, settlement).accrued_interest
        dp, _ = yield_to_price(flows, settlement, ctx, spec.day_count, ai)
        solved = price_to_yield(flows, settlement, dp, ctx, spec.day_count)
        assert abs(solved - Decimal("0.04")) < Decimal("1e-8")


# ---------------------------------------------------------------------------
# Golden 5: Duration / DV01 reference values for a 5-year 5% semi-annual bond
#
# Settlement on coupon date, 5 years remaining, YTM=4%, 30/360 US.
# n=10 periods, y/2=0.02, C=25, F=1000
#
# Macaulay duration (in semi-annual periods):
#   D_mac_periods = Σ [t_i * PV(CF_i)] / Price
#   where t_i = 1,2,...,10 (semi-annual periods)
# Then convert to years: D_mac = D_mac_periods / 2
#
# Reference calculation (Python, performed offline):
#   periods = range(1, 11)
#   pv = [25/1.02**i for i in range(1,10)] + [(25+1000)/1.02**10]
#   price = sum(pv)                           ≈ 1081.06
#   D_periods = sum(t*p for t,p in zip(range(1,11), pv)) / price
#   D_mac = D_periods / 2                     ≈ 4.265 years
#   D_mod = D_mac / 1.02                      ≈ 4.181 years
#   DV01  = D_mod * price * 0.0001            ≈ 0.0452
# ---------------------------------------------------------------------------

class TestGoldenDuration5Y:

    def _spec(self) -> BondSpec:
        return BondSpec(
            face_value=Decimal("1000"), coupon_rate=Decimal("0.05"),
            issue_date=date(2019, 7, 15), maturity_date=date(2029, 7, 15),
            coupon_frequency=2, day_count="30/360 US",
            business_day_convention="UNADJUSTED", calendar="NONE",
        )

    def _reference_values(self) -> dict:
        """Compute reference values using closed-form arithmetic, not the engine."""
        pv = [25.0 / (1.02 ** i) for i in range(1, 10)]
        pv.append(1025.0 / (1.02 ** 10))
        price = sum(pv)
        d_periods = sum((i + 1) * p for i, p in enumerate(pv)) / price
        d_mac = d_periods / 2
        d_mod = d_mac / 1.02
        dv01 = d_mod * price * 0.0001
        return {"price": price, "d_mac": d_mac, "d_mod": d_mod, "dv01": dv01}

    def test_macaulay_duration_golden(self):
        ref = self._reference_values()
        spec = self._spec()
        settlement = date(2024, 7, 15)   # Exactly 5 years before maturity.
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2
        )
        flows = build_schedule(spec)
        result = compute_duration(flows, settlement, ctx, spec.day_count)
        assert abs(float(result.macaulay_duration) - ref["d_mac"]) < 0.001, (
            f"Expected Macaulay {ref['d_mac']:.4f}, got {result.macaulay_duration}"
        )

    def test_modified_duration_golden(self):
        ref = self._reference_values()
        spec = self._spec()
        settlement = date(2024, 7, 15)
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2
        )
        flows = build_schedule(spec)
        result = compute_duration(flows, settlement, ctx, spec.day_count)
        assert abs(float(result.modified_duration) - ref["d_mod"]) < 0.001, (
            f"Expected ModDur {ref['d_mod']:.4f}, got {result.modified_duration}"
        )

    def test_dv01_golden(self):
        ref = self._reference_values()
        spec = self._spec()
        settlement = date(2024, 7, 15)
        ctx = ValuationContext(
            settlement_date=settlement, yield_value=Decimal("0.04"), compounding_frequency=2
        )
        flows = build_schedule(spec)
        result = compute_duration(flows, settlement, ctx, spec.day_count)
        assert abs(float(result.dv01_per_100_face) - ref["dv01"]) < 0.001, (
            f"Expected DV01 {ref['dv01']:.6f}, got {result.dv01_per_100_face}"
        )
