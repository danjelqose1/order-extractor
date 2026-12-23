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
from sqlalchemy import select, delete, update, literal_column
from sqlalchemy.dialects.sqlite import insert

import smart_pdf
import keli_prices

D = Decimal
TTL = 3600
LAYOUT_VERSION = 5
PRIVATE = {"Cache-Control": "private, no-store"}


def normalize(label):
    s = " ".join(label.upper().split())
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = re.sub(r"(?<![A-Z])LOW[ -]*E\b", "LOWE", s)
    s = re.sub(r"(?<![A-Z])(?:WARM[ -]*EDGE|C\.\s*CALDO|CALD)\b", "CALDO", s)
    s = re.sub(r"(?<=\d)\s+(?=CALDO\b|LOWE\b|F\b|MM\b)", "", s)
    s = re.sub(r"(?<![A-Z])(?:SATIN(?:ATO?)?|SANTINAT(?:O)?)\b", "SANT", s)
    s = re.sub(r"(?<=\d)\s+(?=SANT\b)", "", s)
    s = re.sub(r"(?<![\d.])33(?=SANT\b|LOWE\b)", "33.1", s)
    s = re.sub(r"(?<![\d.])3\s*/\s*3(?:\.1)?(?=F\b|SANT\b|LOWE\b)", "33.1", s)
    s = re.sub(r"\s*([+()])\s*", r"\1", s)
    s = re.sub(r"\+(\d{1,2})(?:MM)?\s*\+?CALDO\+", r"+\1CALDO+", s)
    return s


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
    approved = order.get("status") in {
        "approved",
        "in_production",
        "completed",
        "archived",
    }
    printed, subtotals, anchors, headings = smart_pdf.table_totals(
        data,
        grouped,
        normalize,
        signature=keli_prices.spacer_signature if approved else None,
    )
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
        rounded_rows = True
        for row in rows:
            dims = re.fullmatch(
                r"\s*(\d{1,5})\s*[xX×*]\s*(\d{1,5})\s*(?:mm)?\s*",
                row.get("dimension") or "",
                re.I,
            )
            if not dims:
                geometry = None
                break
            single = D(dims[1]) * D(dims[2]) / 1000000
            line = single * row["quantity"]
            geometry += line
            reported = D(str(row["area"] or 0))
            rounded_rows &= reported > 0 and reported in (
                line.quantize(D("0.01"), ROUND_HALF_UP),
                single.quantize(D("0.01"), ROUND_HALF_UP) * row["quantity"],
                line.quantize(D("0.001"), ROUND_HALF_UP),
            )
        page = (rows[0].get("row_location") or {}).get("page")
        groups.append(
            dict(
                key=key if isinstance(key, str) else "",
                glass=rows[0]["type"] or "Unknown glass",
                pieces=pieces,
                page=page,
                anchor=anchors.get(key),
                stated=display(stated),
                area=display(area),
                extracted=display(extracted),
                geometry=display(geometry),
            )
        )
        if approved and isinstance(key, str):
            product = keli_prices.assembly(key, approved=True)
            heading = headings.get(key)
            changed = heading and smart_pdf.description(
                heading
            ) != smart_pdf.description(key)
            if product and (changed or not keli_prices.assembly(key)):
                # Pricing always follows the approved build. Only layout uses the old PDF label.
                groups[-1]["approved_build"] = product.key
                if changed:
                    groups[-1]["pdf_key"] = heading
        if not area or area <= 0:
            groups[-1]["area"] = ""
            warnings.append(f"Group {len(groups)} needs a verified area.")
        if geometry is None or (
            geometry != area and not (rounded_rows and area == extracted)
        ):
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


def router(db, detail, load_catalog):
    api = APIRouter(prefix="/orders/{order_id}/smart-pdf")

    def visual_issuer(data, identify):
        # Bind recognition to the original bytes across requests and workers.
        digest = hashlib.sha256(data).hexdigest()
        with db.read_session() as session:
            cached = session.get(db.SmartPdfIssuer, digest)
            if cached:
                return cached.issuer
        if identify and keli_prices.matches_letterhead(smart_pdf.read_letterhead(data)):
            with db.get_session() as session:
                session.execute(
                    insert(db.SmartPdfIssuer)
                    .values(digest=digest, issuer="keli")
                    .on_conflict_do_nothing()
                )
            return "keli"
        return None

    def source(order_id, version=None, *, identify=False):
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
        if keli_prices.is_keli(order, smart_pdf.header_text(data)):
            customer = "keli"
        elif any(
            g.get("approved_build") or keli_prices.assembly(g["key"])
            for g in groups
            if g["key"]
        ):
            customer = visual_issuer(data, identify) or customer
        ref = ", ".join(order["order_numbers"])
        source_groups = [{k: v for k, v in g.items() if k != "anchor"} for g in groups]
        digest = hashlib.sha256(data)
        digest.update(
            json.dumps(
                [order_id, customer, ref, source_groups, warnings, order["updated_at"]],
                sort_keys=True,
            ).encode()
        )
        stamp = digest.hexdigest()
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
                    .order_by(PDF.saved.desc(), literal_column("rowid").desc())
                )
            ]

    def lookup_rate(session, group, customer, catalog):
        glass = group["key"]
        key = (glass, customer)
        if glass == "CALDO":
            return key, None, ""
        rule = session.get(db.SmartPrice, key)
        if rule or customer != "keli":
            return key, rule, rule.rate if rule else ""
        product = keli_prices.assembly(
            glass, approved=bool(group.get("approved_build"))
        )
        if not product:
            return key, None, ""
        key = (product.key, customer)
        rule = session.get(db.SmartPrice, key)
        if rule:
            return key, rule, rule.rate
        if product.warm_count:
            extra = session.get(db.SmartPrice, ("CALDO", customer))
            if not extra:
                return key, None, ""
            standard = session.get(db.SmartPrice, (product.standard, customer))
            if standard:
                return (
                    key,
                    None,
                    display(D(standard.rate) + product.warm_count * D(extra.rate)),
                )
        parts = keli_prices.component_prices(product, catalog)
        if not parts:
            return key, None, ""
        if product.warm_count:
            parts.extend([extra.rate] * product.warm_count)
        amounts = [D(str(part)) for part in parts]
        group["component_prices"] = [display(n) for n in amounts]
        return key, None, display(sum(amounts))

    def suggest_places(data, info):
        with smart_pdf.document(data) as doc:
            info["pages"], info["places"] = smart_pdf.suggest(
                doc, info["groups"], normalize
            )

    def prepare_rates(info):
        customer = info["customer"]
        catalog = load_catalog()
        with db.read_session() as session:
            for g in info["groups"]:
                g["rates"] = {}
                if not g["key"]:
                    continue
                for scope, client in [("all", ""), ("customer", customer)]:
                    if (scope == "customer" and not client) or (
                        scope == "all" and customer == "keli"
                    ):
                        continue
                    _, rule, rate = lookup_rate(session, g, client, catalog)
                    if (
                        scope == "customer"
                        and g["key"] != "CALDO"
                        and not rule
                        and (customer == "keli" or not g["rates"])
                    ):
                        g["remember_new"] = True
                    if rate:
                        g["rates"][scope] = rate

    @api.get("")
    def prepare(order_id: int):
        data, info = source(order_id)
        suggest_places(data, info)
        prepare_rates(info)
        return info

    @api.post("/generate")
    def generate(order_id: int, prefer_saved: bool = False):
        data, info = source(order_id, identify=True)
        PDF = db.PricedPDF
        if prefer_saved:
            # Reprint the operator's latest revision, including manual rates and placement.
            with db.read_session() as session:
                latest = session.execute(
                    select(PDF.id, PDF.snapshot)
                    .where(PDF.order_id == order_id, PDF.saved.is_not(None))
                    .order_by(PDF.saved.desc(), literal_column("rowid").desc())
                    .limit(1)
                ).first()
                if latest and json.loads(latest.snapshot)["version"] == info["version"]:
                    return {"saved_id": latest.id}
        prepare_rates(info)
        entries = []
        for group in info["groups"]:
            rates = group["rates"]
            rate = rates.get("customer") or rates.get("all", "")
            remember = bool(group.get("remember_new") and rate)
            entries.append(
                Entry(
                    rate=rate,
                    remember="customer" if remember else "",
                    previous=rate if remember else "",
                )
            )
        draft = Draft(version=info["version"], entries=entries)
        quote = calculate(info["groups"], draft)
        # Reuse a validated visual placement only for the same order, PDF, rows and rates.
        with db.read_session() as session:
            recent = session.scalars(
                select(PDF)
                .where(
                    PDF.order_id == order_id,
                    (PDF.saved.is_not(None)) | (PDF.created > time.time() - TTL + 60),
                )
                .order_by(PDF.created.desc())
                .limit(5)
            )
            for row in recent:
                snap = json.loads(row.snapshot)
                if (
                    snap.get("layout_version") == LAYOUT_VERSION
                    and snap.get("model") == smart_pdf.MODEL
                    and snap.get("ai_checked")
                    and snap.get("pages")
                    and snap["version"] == info["version"]
                    and snap["groups"] == info["groups"]
                ):
                    for field in ("pages", "summary", "places", "ai_placed", "missing"):
                        info[field] = snap[field]
                    info["result"] = dict(id=row.id, **snap["quote"])
                    return info
        suggest_places(data, info)
        info["layout_version"] = LAYOUT_VERSION
        info["model"] = smart_pdf.MODEL
        smart_pdf.automatic_layout(data, info, quote["labels"], normalize)
        info["warnings"].extend(info["ai_reviews"])
        missing = []
        for i, (entry, place, group) in enumerate(
            zip(entries, info["places"], info["groups"]), 1
        ):
            if not entry.rate:
                missing.append(
                    f"What is the ALL/m² rate for group {i} ({group['glass']})?"
                )
            if not group["area"]:
                missing.append(f"What area should be billed for group {i}?")
            if not place:
                missing.append(f"Choose a clear position for group {i}.")
            else:
                entry.place = Place(**place)
        if info["summary"]:
            draft.summary = Place(**info["summary"])
        elif len(entries) > 1:
            missing.append("Choose a position for the grand total.")
        info["missing"] = missing
        if not missing and not info["warnings"]:
            info["result"] = make_preview(order_id, data, info, draft)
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
        data, info = source(order_id, draft.version)
        return make_preview(order_id, data, info, draft)

    def make_preview(order_id, data, info, draft):
        PDF = db.PricedPDF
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
            catalog = load_catalog()
            remembered = {}
            for g, e in zip(snap["groups"], snap["draft"]["entries"]):
                if "ai_placed" in snap:
                    scope = snap["customer"] if "customer" in g["rates"] else ""
                    if lookup_rate(session, g, scope, catalog)[2] != e["rate"]:
                        raise HTTPException(
                            409,
                            "Rate changed. Reopen Generate Invoice PDF for the latest price.",
                        )
                if not e["remember"]:
                    continue
                customer = snap["customer"] if e["remember"] == "customer" else ""
                if g["key"] in ("", "CALDO") or (
                    e["remember"] == "customer" and not customer
                ):
                    raise HTTPException(
                        422, "Cannot remember an unknown combination or customer."
                    )
                key, rule, existing = lookup_rate(session, g, customer, catalog)
                if existing != e["previous"]:
                    raise HTTPException(
                        409, "Saved rate changed. Reopen to review or uncheck Remember."
                    )
                rate = display(number(e["rate"]))
                if key in remembered:
                    if remembered[key] != rate:
                        raise HTTPException(
                            409, "Choose one rate to remember for the same combination."
                        )
                    continue
                remembered[key] = rate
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


def import_keli(db, sheet):
    """Insert missing rules atomically, preserving existing factory prices."""
    rates = {}
    for line in sheet.strip().splitlines():
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            raise HTTPException(422, "Each line needs a glass description and rate.")
        glass = normalize(parts[0])
        if glass in rates or (glass != "CALDO" and glass not in keli_prices.THICKNESS):
            raise HTTPException(422, f"Unknown or repeated assembly: {glass}")
        rates[glass] = display(number(parts[1]))
    if set(rates) != set(keli_prices.THICKNESS) | {"CALDO"}:
        raise HTTPException(
            422, "Supply all 26 standard rates and the CALDO supplement."
        )
    with db.get_session() as session:
        model = db.SmartPrice
        added = session.execute(
            insert(model)
            .values([dict(customer="keli", glass=k, rate=v) for k, v in rates.items()])
            .on_conflict_do_nothing()
        ).rowcount
        conflicts = [
            k
            for k, v in rates.items()
            if D(session.get(model, (k, "keli")).rate) != D(v)
        ]
    return dict(added=added, verified=len(rates) - len(conflicts), conflicts=conflicts)
