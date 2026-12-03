"""Exact decimal arithmetic for numeric facts already selected by the host."""

import re
from decimal import Decimal, localcontext


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")


def calculate(operation: str, values: list[str], unit: str = "") -> dict[str, str]:
    """Sum same-unit quantities or subtract the second from the first."""
    if operation not in ("sum", "difference"):
        raise ValueError("operation must be sum or difference")
    if not isinstance(values, list) or not 2 <= len(values) <= 32:
        raise ValueError("values must contain 2 to 32 decimal strings")
    if operation == "difference" and len(values) != 2:
        raise ValueError("difference takes exactly two values")
    if any(not isinstance(value, str) or len(value) > 40 or not _DECIMAL.fullmatch(value) for value in values):
        raise ValueError("each value must be a plain decimal string of at most 40 characters")
    if not isinstance(unit, str) or len(unit) > 40:
        raise ValueError("unit must be a string of at most 40 characters")

    with localcontext() as context:
        # Covers 40-character operands at both ends of the decimal point.
        context.prec = 96
        numbers = [Decimal(value) for value in values]
        result = sum(numbers) if operation == "sum" else numbers[0] - numbers[1]
        return {"value": format(result.normalize(), "f") if result else "0", "unit": unit}
