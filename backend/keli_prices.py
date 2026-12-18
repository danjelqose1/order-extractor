"""KELI's finished-unit selling rates in ALL/m², separate from component costs."""

import re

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


def assembly(key):
    """Accept only complete two-pane descriptions with a known spacer."""
    match = re.fullmatch(
        r"(?:2 VETRI )?((?:33\.1|4)(?:F|LOWE|SANT))\+(\d{2})(?:MM)?(CALDO)?\+"
        r"((?:33\.1|4)(?:F|LOWE|SANT))(?:\s*\(?(\d{2})MM\)?)?",
        key,
    )
    if not match:
        return None
    left, width, warm, right, total = match.groups()
    base = f"{left}+{width}+{right}"
    if base not in THICKNESS or (total and int(total) != THICKNESS[base]):
        return None
    return base, bool(warm)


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
