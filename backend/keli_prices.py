"""KELI's finished-unit selling rates in ALL/m², separate from component costs."""

import math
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


def assembly(key, *, approved=False):
    """Parse alternating panes and spacers. Approved edits can leave an old mm suffix."""
    count = re.match(r"^(\d+)\s*VETR[IO]\s*", key)
    core = key[count.end() :] if count else key
    suffix = re.search(r"(?:\((\d{1,3})MM\)|\s*(\d{1,3})MM)$", core)
    if suffix:
        core = core[: suffix.start()]
    tokens = core.split("+")
    panes = tuple(tokens[::2])
    if len(tokens) % 2 != 1 or (count and int(count[1]) != len(panes)):
        return None
    if not all(
        re.fullmatch(r"(?:\d+(?:\.\d+)?)?[A-Z][A-Z0-9]*", pane) for pane in panes
    ):
        return None
    if len(panes) == 1 and not (count or panes[0][0].isdigit()):
        return None
    widths = []
    for i in range(1, len(tokens), 2):
        spacer = re.fullmatch(r"(\d{1,2})(?:MM)?(CALDO)?", tokens[i])
        if not spacer or not int(spacer[1]):
            return None
        widths.append(int(spacer[1]))
        tokens[i] = str(widths[-1]) + (spacer[2] or "")
    canonical = "+".join(tokens)
    standard = "+".join(
        t.removesuffix("CALDO") if i % 2 else t for i, t in enumerate(tokens)
    )
    if suffix and not approved:
        # KELI counts a single 33.1 laminate as 6 mm and paired laminates as 7 mm each.
        laminates = sum(pane.startswith("33.1") for pane in panes)
        nominal = sum(widths)
        for pane in panes:
            if pane.startswith("33.1"):
                nominal += 6 if laminates == 1 else 7
            elif match := re.fullmatch(r"(\d{1,2})[A-Z][A-Z0-9]*", pane):
                nominal += int(match[1])
            else:
                return None
        if int(suffix[1] or suffix[2]) != THICKNESS.get(standard, nominal):
            return None
    return Assembly(
        canonical,
        standard,
        panes,
        tuple(widths),
        sum(t.endswith("CALDO") for t in tokens[1::2]),
    )


def spacer_signature(key):
    """For matching PDF headings only. Keep pane order, coatings and warm-edge positions."""
    product = assembly(key, approved=True)
    if not product or not product.widths:
        return None
    return product.panes, tuple(
        t.endswith("CALDO") for t in product.key.split("+")[1::2]
    )


def component_prices(product, catalog):
    """Price every component, applying the KELI-specific Satinato rate."""
    parts = []
    for i, pane in enumerate(product.panes):
        name = pane.lower().replace("sant", "satinato")
        if name not in catalog["glassPrices"]:
            name = catalog.get("componentAliases", {}).get(name, name)
        price = 2000 if name == "4satinato" else catalog["glassPrices"].get(name)
        if not price or not math.isfinite(price) or price < 0:
            return None
        parts.append(price)
        if i < len(product.widths):
            spacer = catalog["spacerPrices"].get(product.widths[i], {}).get("normal")
            if not spacer or not math.isfinite(spacer) or spacer < 0:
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
