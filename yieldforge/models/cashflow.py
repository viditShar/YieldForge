"""CashFlow – the atomic unit produced by the schedule builder.

A CashFlow represents a single payment: a date and a non-negative amount.
Using a frozen dataclass keeps it immutable and hashable, which matters
when cash-flow lists are used as dict keys in caching layers later.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class CashFlow:
    """A single dated payment.

    Attributes
    ----------
    payment_date:
        The date on which the payment is made (adjusted for business-day roll).
    coupon_amount:
        Interest component of the payment.  Zero for the final principal flow
        if coupons and principal are listed separately.
    principal_amount:
        Principal component.  Zero for every flow except the final maturity
        payment in a plain bullet bond (and partial amounts for amortisers).
    """

    payment_date: date
    coupon_amount: Decimal
    principal_amount: Decimal

    @property
    def total_amount(self) -> Decimal:
        """Sum of coupon and principal for discounting."""
        return self.coupon_amount + self.principal_amount

    def __post_init__(self) -> None:
        if self.coupon_amount < Decimal(0):
            raise ValueError(
                f"coupon_amount must be non-negative, got {self.coupon_amount}"
            )
        if self.principal_amount < Decimal(0):
            raise ValueError(
                f"principal_amount must be non-negative, got {self.principal_amount}"
            )
