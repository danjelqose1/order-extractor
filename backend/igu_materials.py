"""Spacer frames in the saved pane + gap + pane sequence."""
import re
from typing import List, Optional


def spacer_widths_mm(composition: str) -> Optional[List[Optional[float]]]:
    """None means uncertain frame count. A missing width retains its frame."""
    raw = (composition or "").strip()
    header = re.match(r"^(\d+)\s*vetri?\b\s*", raw, re.I)
    count = int(header[1]) if header else None
    if header:
        raw = raw[header.end():]
    parts = re.split(r"[+/]", raw)
    if len(parts) == 1:
        if count in (1, 2, 3):
            return [None] * (count - 1)
        return None
    if len(parts) % 2 == 0 or any(not pane.strip() for pane in parts[::2]):
        return None
    if count is not None and count != len(parts[::2]):
        return None

    widths = []
    for gap in parts[1::2]:
        match = re.fullmatch(
            r"\s*(\d+(?:[.,]\d+)?)\s*(?:mm)?(?:\s*(?:ar|argon|we|warm edge|c\.?\s*caldo|alu|thermal))*\s*",
            gap, re.I,
        )
        value = float(match[1].replace(",", ".")) if match else 0
        widths.append(value if 1 <= value <= 40 else None)
    return widths
