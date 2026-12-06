"""Validator – fail-fast structural and semantic checks.

Design notes
------------
* validate() returns a list of ValidationError objects rather than raising
  immediately.  This lets a batch repricing job collect all errors for a set
  of bonds and log them together, rather than crashing on the first bad record.
* The caller decides whether to raise: call ``raise_if_invalid()`` for the
  common single-bond case.
* Checks are grouped by scope: BondSpec-only checks first, then
  ValuationContext-only, then cross-checks that need both.
* Every check has an error_code string so downstream code can branch on
  specific failure types without string-matching messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yieldforge.conventions.calendar import supported_calendars
from yieldforge.conventions.day_count import supported_conventions
from yieldforge.models.bond import BondSpec
from yieldforge.models.context import ValuationContext


# ---------------------------------------------------------------------------
# Structured error type
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ValidationError:
    """One validation failure.

    Attributes
    ----------
    error_code:
        Machine-readable identifier (e.g. "MATURITY_BEFORE_ISSUE").
    message:
        Human-readable description.
    field:
        The name of the field or cross-field pair that failed.
    """
    error_code: str
    message: str
    field: str


class ValidationFailed(Exception):
    """Raised by ``raise_if_invalid`` when one or more checks fail."""

    def __init__(self, errors: list[ValidationError]) -> None:
        self.errors = errors
        lines = "\n".join(f"  [{e.error_code}] {e.field}: {e.message}" for e in errors)
        super().__init__(f"Validation failed with {len(errors)} error(s):\n{lines}")


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------

def _check_bond(spec: BondSpec) -> list[ValidationError]:
    errors: list[ValidationError] = []

    # face_value must be positive.
    if spec.face_value <= Decimal(0):
        errors.append(ValidationError(
            error_code="FACE_VALUE_NON_POSITIVE",
            message=f"face_value must be > 0, got {spec.face_value}.",
            field="face_value",
        ))

    # coupon_rate must be non-negative (zero-coupon bonds allowed).
    if spec.coupon_rate < Decimal(0):
        errors.append(ValidationError(
            error_code="COUPON_RATE_NEGATIVE",
            message=f"coupon_rate must be >= 0, got {spec.coupon_rate}.",
            field="coupon_rate",
        ))

    # issue_date must be before maturity_date.
    if spec.issue_date >= spec.maturity_date:
        errors.append(ValidationError(
            error_code="MATURITY_NOT_AFTER_ISSUE",
            message=(
                f"maturity_date ({spec.maturity_date}) must be strictly after "
                f"issue_date ({spec.issue_date})."
            ),
            field="issue_date/maturity_date",
        ))

    # redemption_value must be positive.
    if spec.redemption_value <= Decimal(0):
        errors.append(ValidationError(
            error_code="REDEMPTION_VALUE_NON_POSITIVE",
            message=f"redemption_value must be > 0, got {spec.redemption_value}.",
            field="redemption_value",
        ))

    # day_count must be a known convention.
    if spec.day_count not in supported_conventions():
        errors.append(ValidationError(
            error_code="UNKNOWN_DAY_COUNT",
            message=(
                f"day_count '{spec.day_count}' is not supported. "
                f"Supported: {supported_conventions()}."
            ),
            field="day_count",
        ))

    # calendar must be registered.
    if spec.calendar not in supported_calendars():
        errors.append(ValidationError(
            error_code="UNKNOWN_CALENDAR",
            message=(
                f"calendar '{spec.calendar}' is not registered. "
                f"Registered: {supported_calendars()}."
            ),
            field="calendar",
        ))

    # first_coupon_date, if set, must be after issue and before maturity.
    if spec.first_coupon_date is not None:
        if spec.first_coupon_date <= spec.issue_date:
            errors.append(ValidationError(
                error_code="FIRST_COUPON_NOT_AFTER_ISSUE",
                message=(
                    f"first_coupon_date ({spec.first_coupon_date}) must be after "
                    f"issue_date ({spec.issue_date})."
                ),
                field="first_coupon_date",
            ))
        if spec.first_coupon_date >= spec.maturity_date:
            errors.append(ValidationError(
                error_code="FIRST_COUPON_NOT_BEFORE_MATURITY",
                message=(
                    f"first_coupon_date ({spec.first_coupon_date}) must be before "
                    f"maturity_date ({spec.maturity_date})."
                ),
                field="first_coupon_date",
            ))
    else:
        # Implicit-stub detection: if issue_date does not fall exactly on
        # the back-generated coupon grid (within 1 day), the first coupon
        # period is a stub and must be declared explicitly via first_coupon_date.
        # Silently paying a full coupon for a short first period overpays by
        # up to one full coupon; silently prorating would be less visible than
        # an explicit stub declaration.
        from yieldforge.schedule import _add_months
        from dateutil.relativedelta import relativedelta
        period_months = 12 // spec.coupon_frequency
        # First back-generated date = maturity stepped back to the last
        # regular coupon before issue.  Approximate by working backward
        # from maturity until we pass issue_date.
        d = spec.maturity_date
        first_grid: date | None = None
        for _ in range(1200):  # Safety limit: 100 years at monthly frequency.
            d = spec.maturity_date + relativedelta(months=-(period_months * (_ + 1)))
            if d <= spec.issue_date:
                # d is before issue: the previous step was the first grid date.
                prev_d = spec.maturity_date + relativedelta(months=-(period_months * _))
                first_grid = prev_d
                break
        if first_grid is not None:
            # The regular date one full period before first_grid.
            prev_regular = first_grid + relativedelta(months=-period_months)
            # issue_date should equal prev_regular (± 1 day for month-end clamping).
            if abs((spec.issue_date - prev_regular).days) > 1:
                errors.append(ValidationError(
                    error_code="IMPLICIT_STUB_REQUIRES_FIRST_COUPON_DATE",
                    message=(
                        f"issue_date ({spec.issue_date}) does not fall on the regular "
                        f"coupon grid (nearest grid date before issue: {prev_regular}). "
                        "This creates an implicit stub period. Set first_coupon_date "
                        "explicitly so the stub coupon is prorated correctly."
                    ),
                    field="first_coupon_date",
                ))

    # last_coupon_date, if set, must be after issue and before maturity.
    if spec.last_coupon_date is not None:
        if spec.last_coupon_date <= spec.issue_date:
            errors.append(ValidationError(
                error_code="LAST_COUPON_NOT_AFTER_ISSUE",
                message=(
                    f"last_coupon_date ({spec.last_coupon_date}) must be after "
                    f"issue_date ({spec.issue_date})."
                ),
                field="last_coupon_date",
            ))
        if spec.last_coupon_date >= spec.maturity_date:
            errors.append(ValidationError(
                error_code="LAST_COUPON_NOT_BEFORE_MATURITY",
                message=(
                    f"last_coupon_date ({spec.last_coupon_date}) must be before "
                    f"maturity_date ({spec.maturity_date})."
                ),
                field="last_coupon_date",
            ))

    return errors


def _check_context(ctx: ValuationContext) -> list[ValidationError]:
    errors: list[ValidationError] = []

    # yield_value, if provided, must be in a reasonable range.
    # We allow negative yields (down to -50 %) but reject obviously wrong values.
    if ctx.yield_value is not None:
        if ctx.yield_value < Decimal("-0.50"):
            errors.append(ValidationError(
                error_code="YIELD_BELOW_LOWER_BOUND",
                message=(
                    f"yield_value {ctx.yield_value} is below the solver lower bound "
                    "of -50%. Check units (should be a decimal fraction, not percent)."
                ),
                field="yield_value",
            ))
        if ctx.yield_value > Decimal("2.00"):
            errors.append(ValidationError(
                error_code="YIELD_ABOVE_UPPER_BOUND",
                message=(
                    f"yield_value {ctx.yield_value} exceeds the solver upper bound "
                    "of 200%. Check units (should be a decimal fraction, not percent)."
                ),
                field="yield_value",
            ))

    # Spot curve, if provided, must have strictly increasing tenors.
    if ctx.curve is not None:
        tenors = [t for t, _ in ctx.curve]
        if tenors != sorted(tenors):
            errors.append(ValidationError(
                error_code="CURVE_TENORS_NOT_INCREASING",
                message="Curve tenors must be strictly increasing.",
                field="curve",
            ))
        if len(tenors) != len(set(tenors)):
            errors.append(ValidationError(
                error_code="CURVE_DUPLICATE_TENORS",
                message="Curve has duplicate tenors.",
                field="curve",
            ))

    # compounding_frequency, if set, must be a valid positive integer.
    if ctx.compounding_frequency is not None and ctx.compounding_frequency <= 0:
        errors.append(ValidationError(
            error_code="COMPOUNDING_FREQUENCY_NON_POSITIVE",
            message=(
                f"compounding_frequency must be a positive integer, "
                f"got {ctx.compounding_frequency}."
            ),
            field="compounding_frequency",
        ))

    return errors


def _check_cross(spec: BondSpec, ctx: ValuationContext) -> list[ValidationError]:
    errors: list[ValidationError] = []

    # settlement_date must be on or before maturity.
    if ctx.settlement_date > spec.maturity_date:
        errors.append(ValidationError(
            error_code="SETTLEMENT_AFTER_MATURITY",
            message=(
                f"settlement_date ({ctx.settlement_date}) is after "
                f"maturity_date ({spec.maturity_date})."
            ),
            field="settlement_date/maturity_date",
        ))

    # settlement_date must be on or after issue_date.
    if ctx.settlement_date < spec.issue_date:
        errors.append(ValidationError(
            error_code="SETTLEMENT_BEFORE_ISSUE",
            message=(
                f"settlement_date ({ctx.settlement_date}) is before "
                f"issue_date ({spec.issue_date})."
            ),
            field="settlement_date/issue_date",
        ))

    return errors


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate(
    spec: BondSpec,
    ctx: ValuationContext,
) -> list[ValidationError]:
    """Run all validation checks and return the full error list.

    Returns an empty list if everything is valid.
    """
    errors: list[ValidationError] = []
    errors.extend(_check_bond(spec))
    errors.extend(_check_context(ctx))
    errors.extend(_check_cross(spec, ctx))
    return errors


def raise_if_invalid(
    spec: BondSpec,
    ctx: ValuationContext,
) -> None:
    """Validate and raise ``ValidationFailed`` if any errors are found.

    Use this in single-bond code paths where failure should be immediate.
    """
    errors = validate(spec, ctx)
    if errors:
        raise ValidationFailed(errors)
