# YieldForge

A deterministic, high-performance fixed-income bond pricing engine written in Python.

## Overview

YieldForge prices fixed-rate bonds from first principles: given a term sheet and a valuation context (settlement date, yield or spot curve), it produces dirty/clean prices, accrued interest, yield-to-maturity, Macaulay/modified duration, DV01, and convexity.

The engine is designed for correctness and reproducibility over speed — every calculation traces back to a single discounting function, and all risk measures call that function directly rather than reimplementing discounting.

## Features

- **Day-count conventions**: ACT/ACT ICMA, ACT/360, ACT/365 Fixed, 30/360 US, 30E/360
- **Business-day roll**: Following, Modified Following, Preceding, Unadjusted
- **Schedule generation**: regular, short first stub, long first stub, implicit stub
- **Pricing**: dirty price, clean price, accrued interest
- **Yield solver**: Brent's method with wider-bracket fallback; supports negative yields
- **Risk measures**: Macaulay duration, modified duration, DV01, convexity (analytical + finite-difference cross-check)
- **Price approximation**: second-order Taylor expansion using duration + convexity

## Project Structure

```
yieldforge/
├── models/          # BondSpec, ValuationContext, CashFlow (frozen dataclasses)
├── conventions/     # Day-count calculators (strategy pattern), calendar roll
├── validator.py     # Fail-fast validation returning structured error list
├── schedule.py      # Cash-flow schedule builder + coupon bracket lookup
├── accrued.py       # Accrued interest
├── pricing/
│   ├── core.py      # PricingCore: single dirty_price() function
│   └── solver.py    # YieldSolver: Brent root-finder wrapping PricingCore
└── risk/
    ├── duration.py  # Macaulay, Modified duration, DV01
    └── convexity.py # Convexity (analytical + bump), price approximation
```

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python 3.12+. Dependencies: `numpy`, `scipy`, `python-dateutil`.

## Running Tests

```bash
python -m pytest tests/ -v
```

125 tests covering: day-count fractions, schedule generation (including stubs), accrued interest, pricing core (closed-form golden values), yield solver round-trips, risk measures (analytical vs. bump cross-checks), and 5 golden fixture families.

## Quick Example

```python
from datetime import date
from decimal import Decimal
from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext
from yieldforge.schedule import build_schedule
from yieldforge.accrued import compute_accrued
from yieldforge.pricing.core import dirty_price
from yieldforge.pricing.solver import yield_to_price, price_to_yield
from yieldforge.risk.duration import compute_duration
from yieldforge.risk.convexity import compute_convexity

spec = BondSpec(
    face_value=Decimal("1000"),
    coupon_rate=Decimal("0.05"),
    issue_date=date(2020, 1, 15),
    maturity_date=date(2030, 1, 15),
    coupon_frequency=2,
    day_count="30/360 US",
    business_day_convention="MODIFIED_FOLLOWING",
    calendar="NONE",
)
ctx = ValuationContext(
    settlement_date=date(2024, 7, 15),
    yield_value=Decimal("0.045"),
    compounding_frequency=2,
)
flows = build_schedule(spec)
ai    = compute_accrued(spec, ctx.settlement_date)
dp, cp = yield_to_price(flows, ctx.settlement_date, ctx, spec.day_count,
                         ai.accrued_interest)
dur   = compute_duration(flows, ctx.settlement_date, ctx, spec.day_count)
cx    = compute_convexity(flows, ctx.settlement_date, ctx, spec.day_count)

print(f"Dirty price:        {dp:.4f}")
print(f"Clean price:        {cp:.4f}")
print(f"Accrued interest:   {ai.accrued_interest:.4f}")
print(f"Modified duration:  {dur.modified_duration:.4f} years")
print(f"DV01 (per 100):     {dur.dv01_per_100_face:.6f}")
print(f"Convexity:          {cx.convexity:.4f}")
```

## Design Decisions

**Single discounting function**: `PricingCore.dirty_price()` is the only place discounting is implemented. Duration, convexity, and the yield solver all call it — they never re-implement NPV calculation.

**ACT/ACT ICMA year fractions**: accumulated period-by-period (ICMA Rule 251), not computed as a single fraction from settlement to distant dates. This is the correct treatment when the schedule spans multiple calendar years with different lengths.

**Frozen dataclasses**: `BondSpec` and `ValuationContext` are immutable. Historical repricing is a list of contexts mapped over a fixed spec — no hidden state.

**Structured errors**: the validator returns `list[ValidationError]` rather than raising immediately, so batch repricing jobs can log all invalid records before stopping.

**Brent solver**: globally convergent within any bracket that straddles zero. Newton-Raphson is not used as the primary method because it diverges for zero-coupon bonds, very long maturities, and near-zero/negative yields.
