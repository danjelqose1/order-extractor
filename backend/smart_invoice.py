"""Non-fiscal order pricing. The platform database is the factory boundary."""

import base64
import hashlib
import json
import re
import time
from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import select, delete, update
from sqlalchemy.dialects.sqlite import insert

import smart_pdf

D = Decimal
TTL = 3600
PRIVATE = {"Cache-Control": "private, no-store"}


def normalize(label):
    s = " ".join(label.upper().split())
    s = re.sub(r"(?<![A-Z])LOW[ -]*E\b", "LOWE", s)
    s = re.sub(r"(?<![A-Z])WARM[ -]*EDGE\b", "CALDO", s)
    s = re.sub(r"(?<=\d)\s+(?=CALDO\b|LOWE\b|F\b|MM\b)", "", s)
    return re.sub(r"\s*([+()])\s*", r"\1", s)


def display(n):
    if n is None:
        return ""
    return format(n.normalize(), "f")


def groups_for(order, data):
    grouped = {}
    warnings = []
    for i, row in enumerate(order["rows"]):
        glass = (row.get("type") or "").strip()
        key = normalize(glass)
        if (
            key in ("", "?", "-", "N/A", "—")
            or "?" in key
            or re.search(r"\b(UNKNOWN|UNRESOLVED|UNSPECIFIED|MISSING|AMBIGUOUS)\b", key)
        ):
            key = ""
            warnings.append(f"Check glass at row {i+1}. No automatic price.")
        grouped.setdefault(key or ("row", i), []).append(row)
    if not grouped:
        raise HTTPException(422, "No extracted rows. Review the order first.")
    printed, subtotals = smart_pdf.table_totals(data, grouped, normalize)
    units = order.get("declared_units")
    declared = order.get("declared_area")
    if printed:
        if (units is not None and units != printed[0]) or (
            declared is not None and D(str(declared)) != D(printed[1])
        ):
            warnings.append("Printed total differs from extraction. Check the PDF.")
        units, declared = printed
    groups = []
    for key, rows in grouped.items():
        pieces = sum(r["quantity"] for r in rows)
        if any(r["quantity"] <= 0 for r in rows):
            raise HTTPException(
                422, "Missing piece count. Correct the order before pricing."
            )
        areas = [D(str(r["area"] or 0)) for r in rows]
        extracted = sum(areas) if min(areas) > 0 else None
        area = extracted
        stated = None
        if len(grouped) == 1 and declared is not None:
            stated = D(str(declared))
        elif key in subtotals:
            qty, surface = subtotals[key]
            if qty == pieces:
                stated = D(surface)
            else:
                warnings.append(
                    f"Group {len(groups)+1} subtotal has a different piece count."
                )
        if stated is not None:
            area = stated
            if area != extracted:
                warnings.append(
                    f"Group {len(groups)+1} stated area differs from extracted rows."
                )
        geometry = D(0)
        for row in rows:
            dims = re.fullmatch(
                r"\s*(\d{1,5})\s*[xX×*]\s*(\d{1,5})\s*(?:mm)?\s*",
                row.get("dimension") or "",
                re.I,
            )
            if not dims:
                geometry = None
                break
            geometry += D(dims[1]) * D(dims[2]) * row["quantity"] / 1000000
        page = (rows[0].get("row_location") or {}).get("page")
        groups.append(
            dict(
                key=key if isinstance(key, str) else "",
                glass=rows[0]["type"] or "Unknown glass",
                pieces=pieces,
                page=page,
                stated=display(stated),
                area=display(area),
                extracted=display(extracted),
                geometry=display(geometry),
            )
        )
        if not area or area <= 0:
            warnings.append(f"Group {len(groups)} needs a verified area.")
        if geometry is None or geometry != area:
            warnings.append(
                f"Check group {len(groups)} against the PDF. Geometry differs or is unavailable."
            )
    if units is not None and units != sum(g["pieces"] for g in groups):
        warnings.append(f"Document states {units} pieces. Check extracted counts.")
    if declared is None:
        warnings.append("No confirmed document total. Verify the extracted row areas.")
    elif len(groups) > 1 and sum(D(g["area"] or 0) for g in groups) != D(str(declared)):
        warnings.append(
            f"Document total {declared} m² differs from billable group areas. Check each group."
        )
    return groups, warnings


class Place(BaseModel):
    page: int = Field(ge=1)
    x: float = Field(ge=0, le=5000)
    y: float = Field(ge=0, le=5000)
    size: int = Field(default=12, ge=8, le=18)


class Entry(BaseModel):
    display_area: str = ""
    rate: str = ""
    override: str = ""
    place: Place | None = None
    remember: Literal["", "customer", "all"] = ""
    previous: str = ""


class Draft(BaseModel):
    version: str = Field(min_length=64, max_length=64)
    entries: list[Entry] = Field(min_length=1, max_length=500)
    rounding: Literal["1", "0.01"] = "1"
    adjustment: str = ""
    summary: Place | None = None
    checked: bool = False


def number(value, signed=False):
    if not re.fullmatch(r"-?[0-9]{1,9}(?:[.,][0-9]{1,6})?", value):
        raise HTTPException(422, "Use plain numbers with up to six decimal places.")
    n = D(value.replace(",", "."))
    if not signed and n <= 0:
        raise HTTPException(422, "Prices and billable areas must be positive.")
    return n


def calculate(groups, draft):
    if len(groups) != len(draft.entries):
        raise HTTPException(409, "Order changed. Reopen pricing.")

    def money(n):
        return n.quantize(D(draft.rounding), rounding=ROUND_HALF_UP)

    adj = number(draft.adjustment or "0", True)
    if money(adj) != adj:
        raise HTTPException(422, "Adjustment must match the selected rounding.")
    total = adj
    labels = []
    amounts = []
    for group, item in zip(groups, draft.entries):
        area = item.override or group["area"]
        if area and item.rate:
            a, r = number(area), number(item.rate)
            with localcontext() as context:
                context.prec = 36
                sub = money(a * r)
            total += sub
            amounts.append(display(sub))
            labels.append(f"{display(a)} × {display(r)} = {display(sub)}")
        else:
            amounts.append("")
            labels.append("")
    complete = all(labels)
    if complete and total < 0:
        raise HTTPException(422, "Discount exceeds subtotal.")
    if complete and (adj or len(labels) > 1):
        labels.append(
            (
                f"{display(total-adj)} {'+' if adj>0 else '-'} {display(abs(adj))} = "
                if adj
                else "Total "
            )
            + display(total)
            + " ALL"
        )
    return dict(
        labels=labels, amounts=amounts, total=display(total) if complete else ""
    )


def router(db, detail):
    api = APIRouter(prefix="/orders/{order_id}/smart-pdf")

    def source(order_id, version=None):
        order = detail(order_id)
        raw = (order.get("extraction") or {}).get("raw_input") or ""
        if not raw.startswith("data:application/pdf;base64,"):
            raise HTTPException(404, "Original PDF unavailable for this order.")
        try:
            data = base64.b64decode(raw.split(",", 1)[1], validate=True)
        except ValueError:
            raise HTTPException(422, "Invalid original PDF.")
        groups, warnings = groups_for(order, data)
        customer = " ".join((order.get("client_name") or "").casefold().split())
        ref = ", ".join(order["order_numbers"])
        stamp = hashlib.sha256(
            data
            + json.dumps(
                [order_id, customer, ref, groups, warnings, order["updated_at"]],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if version is not None and version != stamp:
            raise HTTPException(409, "Order changed. Reopen pricing.")
        return data, dict(
            groups=groups,
            warnings=warnings,
            version=stamp,
            customer=customer,
            client=order.get("client_name") or order.get("client"),
            reference=ref,
        )

    def record(row):
        return dict(id=row.id, saved=row.saved, total=row.total)

    @api.get("/history")
    def history(order_id: int):
        PDF = db.PricedPDF
        with db.read_session() as session:
            if not session.get(db.Order, order_id):
                raise HTTPException(404, "Order not found")
            return [
                record(row)
                for row in session.scalars(
                    select(PDF)
                    .where(PDF.order_id == order_id, PDF.saved.is_not(None))
                    .order_by(PDF.saved.desc())
                )
            ]

    @api.get("")
    def prepare(order_id: int):
        data, info = source(order_id)
        with smart_pdf.document(data) as doc:
            info["pages"], info["places"] = smart_pdf.suggest(
                doc, info["groups"], normalize
            )
        with db.read_session() as session:
            for g in info["groups"]:
                g["rates"] = {}
                if g["key"]:
                    for scope, client in [("all", ""), ("customer", info["customer"])]:
                        if scope == "customer" and not client:
                            continue
                        rule = session.get(db.SmartPrice, (g["key"], client))
                        if rule:
                            g["rates"][scope] = rule.rate
        return info

    @api.post("/assist/{page}")
    def assist(order_id: int, page: int, version: str):
        data, info = source(order_id, version)
        return smart_pdf.assist(data, page, info["groups"])

    @api.post("/quote")
    def quote(order_id: int, draft: Draft):
        # Live arithmetic only. Preview always re-reads authoritative areas and version.
        with db.read_session() as session:
            if not session.get(db.Order, order_id):
                raise HTTPException(404, "Order not found")
        return calculate([{"area": e.display_area} for e in draft.entries], draft)

    @api.post("/preview")
    def preview(order_id: int, draft: Draft):
        PDF = db.PricedPDF
        data, info = source(order_id, draft.version)
        groups = info["groups"]
        quote = calculate(groups, draft)
        if not quote["total"]:
            raise HTTPException(422, "Enter every rate and billable area.")
        if info["warnings"] and not draft.checked:
            raise HTTPException(422, "Check flagged values against the original first.")
        for entry, group in zip(draft.entries, groups):
            entry.display_area = group["area"]
        places = [e.place for e in draft.entries] + [draft.summary]
        pdf = smart_pdf.annotate(data, list(zip(quote["labels"], places)))
        snapshot = json.dumps(
            dict(**info, draft=draft.model_dump(), quote=quote), sort_keys=True
        )
        token = hashlib.sha256(snapshot.encode()).hexdigest()
        now = int(time.time())
        with db.get_session() as session:
            session.execute(
                delete(PDF).where(PDF.saved.is_(None), PDF.created < now - TTL)
            )
            session.execute(
                insert(PDF)
                .values(
                    id=token,
                    order_id=order_id,
                    created=now,
                    total=quote["total"],
                    snapshot=snapshot,
                    pdf=pdf,
                )
                .on_conflict_do_nothing()
            )
        return dict(id=token, **quote)

    def lookup(session, order_id, token):
        PDF = db.PricedPDF
        row = session.get(PDF, token)
        if (
            not row
            or row.order_id != order_id
            or not session.get(db.Order, order_id)
            or (not row.saved and row.created < time.time() - TTL)
        ):
            raise HTTPException(404, "Document unavailable. Preview again.")
        return row

    @api.get("/page/{page}")
    def render(order_id: int, page: int, version: str, token: str = ""):
        if token:
            with db.read_session() as session:
                data = lookup(session, order_id, token).pdf
        else:
            data, _ = source(order_id, version)
        with smart_pdf.document(data) as doc:
            if not 1 <= page <= len(doc):
                raise HTTPException(404, "Page not found")
            return Response(
                smart_pdf.raster(doc[page - 1]).tobytes("png"),
                media_type="image/png",
                headers=PRIVATE,
            )

    @api.post("/save/{token}")
    def save(order_id: int, token: str):
        PDF = db.PricedPDF
        with db.get_session() as session:
            # Acquire the SQLite write lock before checking for retries or price conflicts.
            session.execute(
                update(PDF)
                .where(PDF.order_id == order_id, PDF.id == token)
                .values(created=PDF.created)
            )
            row = lookup(session, order_id, token)
            if row.saved:
                return record(row)
            snap = json.loads(row.snapshot)
            source(order_id, snap["version"])
            for g, e in zip(snap["groups"], snap["draft"]["entries"]):
                if not e["remember"]:
                    continue
                customer = snap["customer"] if e["remember"] == "customer" else ""
                if not g["key"] or (e["remember"] == "customer" and not customer):
                    raise HTTPException(
                        422, "Cannot remember an unknown combination or customer."
                    )
                key = (g["key"], customer)
                rule = session.get(db.SmartPrice, key)
                if (rule.rate if rule else "") != e["previous"]:
                    raise HTTPException(
                        409, "Saved rate changed. Reopen to review or uncheck Remember."
                    )
                rate = display(number(e["rate"]))
                if rule:
                    rule.rate = rate
                else:
                    session.add(
                        db.SmartPrice(glass=key[0], customer=customer, rate=rate)
                    )
            row.saved = int(time.time())
            return record(row)

    @api.get("/file/{token}")
    def download(order_id: int, token: str):
        with db.read_session() as session:
            row = lookup(session, order_id, token)
            if not row.saved:
                raise HTTPException(404, "Preview must be saved first.")
            return Response(
                row.pdf,
                media_type="application/pdf",
                headers={
                    **PRIVATE,
                    "Content-Disposition": f'inline; filename="priced-{order_id}.pdf"',
                },
            )

    return api
