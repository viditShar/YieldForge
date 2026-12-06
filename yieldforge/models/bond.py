"""BondSpec – the static term sheet of a fixed-rate bond.

Design notes
------------
* Frozen dataclass: once constructed, a BondSpec is immutable.  This makes it
  safe to share across threads and to use as a cache key.
* All monetary values are stored as Decimal to avoid floating-point drift in
  coupon calculations (e.g. a 3-basis-point coupon on a large face value).
* String fields that name conventions (day_count, bdc, calendar) are validated
  by the Validator module, not here.  BondSpec is a pure data holder.
* coupon_rate is stored as a decimal fraction (0.05 = 5 %).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal


# Allowed coupon frequency values (payments per year).
CouponFrequency = Literal[1, 2, 4, 12]

# Named day-count conventions supported by DayCountCalculator.
DayCountConvention = Literal[
    "ACT/ACT ICMA",
    "ACT/360",
    "ACT/365",
    "30/360 US",
    "30E/360",
]

# Business-day roll conventions supported by CalendarRoll.
BusinessDayConvention = Literal[
    "FOLLOWING",
    "MODIFIED_FOLLOWING",
    "PRECEDING",
    "UNADJUSTED",
]


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Complete static description of a fixed-rate bullet bond.

    Parameters
    ----------
    face_value:
        Par / notional amount (e.g. Decimal("1000")).
    coupon_rate:
        Annual coupon as a decimal fraction (e.g. Decimal("0.05") for 5 %).
    issue_date:
        The date the bond was originally issued.  Used to detect stub periods.
    maturity_date:
        Final maturity / redemption date.
    coupon_frequency:
        Number of coupon payments per year (1=annual, 2=semi-annual, 4=quarterly).
    day_count:
        Day-count convention name, e.g. "ACT/ACT ICMA".
    business_day_convention:
        How raw coupon dates that fall on non-business days are adjusted.
    calendar:
        Named calendar used for business-day determination, e.g. "TARGET", "NYC".
    first_coupon_date:
        Explicit first coupon date.  If None the schedule builder derives it
        from issue_date and coupon_frequency (regular first coupon assumed).
    last_coupon_date:
        Explicit last coupon date before maturity.  If None the schedule
        builder derives it (regular last coupon assumed).
    redemption_value:
        Amount paid at maturity per 100 face, usually Decimal("100").  Set
        below par for discount redemption structures.
    """

    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    coupon_frequency: CouponFrequency
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention
    calendar: str
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None
    redemption_value: Decimal = Decimal("100")

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def coupon_period_months(self) -> int:
        """Number of months between regular coupon dates."""
        return 12 // self.coupon_frequency

    @property
    def periodic_coupon_rate(self) -> Decimal:
        """Coupon amount per period per unit of face value."""
        return self.coupon_rate / Decimal(self.coupon_frequency)

    @property
    def periodic_coupon_amount(self) -> Decimal:
        """Coupon cash amount per period in face-value currency units."""
        return self.face_value * self.periodic_coupon_rate
