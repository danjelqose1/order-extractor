"""Surface area for Python-rendered production documents and batch plans."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def production_area_m2(width_mm, height_mm, quantity) -> Decimal:
    # For shaped glass the supplied dimensions describe the rectangular cutting blank.
    try:
        width, height, count = (Decimal(str(value)) for value in (width_mm, height_mm, quantity))
    except InvalidOperation:
        return Decimal(0)
    if not all(value.is_finite() and value > 0 for value in (width, height, count)):
        return Decimal(0)
    if count != count.to_integral_value():
        return Decimal(0)
    return width * height * count / 1_000_000


def round_production_area(area: Decimal | int) -> Decimal:
    return Decimal(area).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
