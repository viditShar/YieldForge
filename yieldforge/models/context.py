"""ValuationContext – per-request pricing parameters.

Design notes
------------
* Frozen dataclass: a ValuationContext encapsulates one specific pricing
  request.  Immutability means you can run batch / historical repricing by
  building a list of contexts and mapping them over a fixed BondSpec without
  any shared-state risk.
* yield_value and curve are mutually exclusive:
    - yield_value: flat-yield / YTM-based pricing (most common for analytics).
    - curve: list of (tenor_years, spot_rate) pairs for curve-based discounting.
  Exactly one must be provided; the Validator enforces this.
* compounding_frequency: how the yield is quoted.
    - None  → continuous compounding
    - int   → periodic (1=annual, 2=semi-annual, etc.)
  Must agree with what the bond's market convention expects; the Validator
  cross-checks this against BondSpec.coupon_frequency when quote_type is YTM.
* quote_type:
    - "CLEAN"  → price input/output is the clean price
    - "DIRTY"  → price input/output is the dirty (full) price
    - "YIELD"  → no price input; the solver derives it
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal


QuoteType = Literal["CLEAN", "DIRTY", "YIELD"]


@dataclass(frozen=True, slots=True)
class ValuationContext:
    """Immutable container for one pricing request.

    Parameters
    ----------
    settlement_date:
        The date cash is exchanged.  Accrued interest is computed to this date.
    yield_value:
        Flat annual yield as a decimal fraction (e.g. Decimal("0.045")).
        Mutually exclusive with *curve*.
    curve:
        Spot-rate curve as a tuple of (tenor_years: float, rate: Decimal) pairs.
        Tenors must be strictly increasing.  Mutually exclusive with *yield_value*.
    compounding_frequency:
        Periods per year for yield compounding.  None = continuous.
        Defaults to None so callers must be explicit.
    quote_type:
        Whether input / output prices are clean, dirty, or yield-derived.
    day_count_override:
        If set, overrides the BondSpec's day_count for this valuation only.
        Useful for comparing conventions without altering the term sheet.
    """

    settlement_date: date
    yield_value: Decimal | None = None
    curve: tuple[tuple[float, Decimal], ...] | None = None
    compounding_frequency: int | None = None
    quote_type: QuoteType = "CLEAN"
    day_count_override: str | None = None

    def __post_init__(self) -> None:
        # Basic mutual-exclusion guard (full validation is in Validator).
        both = self.yield_value is not None and self.curve is not None
        neither = self.yield_value is None and self.curve is None
        if both:
            raise ValueError(
                "Provide either yield_value or curve, not both."
            )
        if neither:
            raise ValueError(
                "Provide exactly one of yield_value or curve."
            )

    @property
    def is_flat_yield(self) -> bool:
        """True when using a single flat yield rather than a spot curve."""
        return self.yield_value is not None

    @property
    def effective_compounding(self) -> int | None:
        """Compounding frequency for discounting (None = continuous)."""
        return self.compounding_frequency
