"""KELI's finished-unit selling rates in ALL/m², separate from component costs."""

import re
from dataclasses import dataclass

# Package thickness is part of the match. Selling rates live in the factory database.
THICKNESS = {
    "4F+20+4SANT": 28,
    "4F+20+4F": 28,
    "4F+20+4LOWE": 28,
    "33.1F+14+33.1F": 28,
    "33.1F+14+33.1LOWE": 28,
    "33.1F+14+33.1SANT": 28,
    "33.1F+18+4LOWE": 28,
    "33.1SANT+18+4LOWE": 28,
    "33.1F+18+4SANT": 28,
    "33.1SANT+14+33.1LOWE": 28,
    "4F+22+4SANT": 30,
    "4F+22+4F": 30,
    "4F+22+4LOWE": 30,
    "33.1F+16+33.1F": 30,
    "33.1F+16+33.1LOWE": 30,
    "33.1F+16+33.1SANT": 30,
    "33.1F+20+4LOWE": 30,
    "33.1SANT+20+4LOWE": 30,
    "33.1F+20+4SANT": 30,
    "4F+24+4SANT": 32,
    "33.1F+22+4LOWE": 32,
    "33.1SANT+22+4LOWE": 32,
    "33.1F+20+33.1LOWE": 32,
    "33.1SANT+20+33.1LOWE": 32,
    "33.1F+18+33.1LOWE": 30,
    "33.1SANT+18+33.1LOWE": 30,
}


@dataclass(frozen=True)
class Assembly:
    key: str
    standard: str
    panes: tuple[str, ...]
    widths: tuple[int, ...]
    warm_count: int


def assembly(key):
    """Validate the complete composition before looking up any component price."""
    match = re.fullmatch(
        r"(?:(2|3) VETRI )?((?:33\.1|4)(?:F|LOWE|SANT)"
        r"(?:\+\d{1,2}(?:MM)?(?:CALDO)?\+(?:33\.1|4)(?:F|LOWE|SANT)){1,2})"
        r"(?:\((\d{2})MM\)|\s*(\d{2})MM)?",
        key,
    )
    if not match:
        return None
    count, core, wrapped, bare = match.groups()
    tokens = core.replace("MM", "").split("+")
    panes = tuple(tokens[::2])
    widths = tuple(int(t.removesuffix("CALDO")) for t in tokens[1::2])
    if count and int(count) != len(panes):
        return None
    for i, width in enumerate(widths):
        tokens[2 * i + 1] = str(width) + (
            "CALDO" if tokens[2 * i + 1].endswith("CALDO") else ""
        )
    canonical = "+".join(tokens)
    standard = canonical.replace("CALDO", "")
    # KELI labels a single laminate + 4 mm as 10 mm of panes, two laminates as 14.
    laminates = sum(pane.startswith("33.1") for pane in panes)
    nominal = sum(widths) + 4 * len(panes) + (2 if laminates == 1 else 3 * laminates)
    if (wrapped or bare) and int(wrapped or bare) != THICKNESS.get(standard, nominal):
        return None
    return Assembly(
        canonical,
        standard,
        panes,
        widths,
        canonical.count("CALDO"),
    )


def component_prices(product, catalog):
    """Use the agreed factory defaults without changing any other customer's prices."""
    parts = []
    for i, pane in enumerate(product.panes):
        name = pane.lower().replace("sant", "satinato")
        price = 2000 if pane == "4SANT" else catalog["glassPrices"].get(name)
        if not price:
            return None
        parts.append(price)
        if i < len(product.widths):
            spacer = catalog["spacerPrices"].get(product.widths[i], {}).get("normal")
            if not spacer:
                return None
            parts.append(spacer)
    return parts


def is_keli(order, header):
    customer = " ".join((order.get("client_name") or "").upper().split())
    if (order.get("source_metadata") or {}).get("document_format") == "KELI":
        return True
    if customer in {
        "KELI",
        "KELI ALBANIA",
        "KELI WINDOWS",
        "KELI WINDOWS & DOORS",
        "KELI SHPK",
    }:
        return True
    # KELI's CLIENTE field often contains the end customer or job, not KELI.
    if re.search(r"(?im)^\s*KELI(?: ALBANIA| WINDOWS & DOORS)?\s*$", header):
        return True
    return bool(
        re.search(r"(?<![\w.-])(?:www\.)?keliwindows\.com(?![\w.-])", header, re.I)
    )


def matches_letterhead(fields):
    if not isinstance(fields, dict):
        return False
    logo = str(fields.get("logo", "")).strip().upper()
    domain = str(fields.get("domain", "")).strip().lower().removeprefix("www.")
    tax_id = str(fields.get("tax_id", "")).strip().upper()
    return logo in {
        "KELI",
        "KELI WINDOWS & DOORS",
        "KELI QUALITY WINDOWS & DOORS",
    } and (domain == "keliwindows.com" or tax_id == "L31309504R")
