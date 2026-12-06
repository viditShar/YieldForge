"""AccruedInterest – interest accrued from the last coupon to settlement.

Design notes
------------
* Accrued interest is computed as:
      AI = face_value × coupon_rate × DCF(last_coupon, settlement)
  where DCF uses the bond's own day-count convention.
* For ACT/ACT ICMA the reference period is [prev_coupon, next_coupon] (the
  full coupon period bracketing settlement).  This matches Bloomberg FWDS and
  ISMA Rule 251 exactly.
* For fixed-denominator conventions (ACT/360, ACT/365, 30/360, 30E/360) the
  ref_start / ref_end arguments to day_count_fraction are ignored, so the
  same call works for all conventions without branching here.
* Zero-coupon bonds: coupon_rate = 0 → accrued = 0 always.
* Settlement on a coupon date: prev_coupon == settlement → DCF = 0 → accrued = 0.
* Ex-dividend logic (negative accrued pre-payment) is out of scope.

Returns
-------
AccruedResult
    A small named container holding the accrued amount and the accrual
    fraction, so callers can inspect both without recomputing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yieldforge.conventions.day_count import day_count_fraction
from yieldforge.models.bond import BondSpec
from yieldforge.schedule import first_stub_accrual_year_fraction, prev_next_coupon


@dataclass(frozen=True, slots=True)
class AccruedResult:
    """Result of an accrued-interest calculation.

    Attributes
    ----------
    accrued_interest:
        The accrued interest amount in the same currency units as face_value.
    accrual_fraction:
        The day-count fraction from last coupon to settlement.
    prev_coupon:
        The adjusted last coupon date used as the accrual start.
    next_coupon:
        The adjusted next coupon date used as the reference period end.
    """
    accrued_interest: Decimal
    accrual_fraction: Decimal
    prev_coupon: date
    next_coupon: date


def compute_accrued(spec: BondSpec, settlement: date) -> AccruedResult:
    """Compute accrued interest for *spec* as of *settlement*.

    Parameters
    ----------
    spec:
        The bond term sheet.
    settlement:
        The valuation / settlement date.

    Returns
    -------
    AccruedResult

    Raises
    ------
    ValueError
        If settlement is outside the bond's life.
    """
    bracket = prev_next_coupon(spec, settlement)

    # Day-count fraction from last coupon (or issue) to settlement.
    #
    # If settlement is in the FIRST coupon period, accrual runs from
    # issue_date and — for ICMA — uses the regular reference period (short
    # stub) or a two-piece split (long stub).  This is handled by
    # first_stub_accrual_year_fraction, which is shared with the pricer.
    if (
        bracket.prev_coupon_unadj == spec.issue_date
        and settlement > spec.issue_date
        and spec.day_count == "ACT/ACT ICMA"
    ):
        dcf = first_stub_accrual_year_fraction(spec, settlement)
    else:
        dcf = day_count_fraction(
            convention=spec.day_count,
            start=bracket.prev_coupon_unadj,
            end=settlement,
            ref_start=bracket.icma_ref_start,
            ref_end=bracket.icma_ref_end,
            freq=spec.coupon_frequency,
        )

    accrued = spec.face_value * spec.coupon_rate * dcf

    return AccruedResult(
        accrued_interest=accrued,
        accrual_fraction=dcf,
        prev_coupon=bracket.prev_coupon,
        next_coupon=bracket.next_coupon,
    )
