"""Read-only Mother Sheet printout used exclusively by Manual Orders' Print action."""


from pdf_runtime import pdf_operation
from collections import OrderedDict
from datetime import date
from decimal import Decimal
from io import BytesIO
import re
from xml.sax.saxutils import escape

import fitz
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

from production_area import production_area_m2, round_production_area


def _dimension_cm(value):
    # Decimal avoids rounding fractional millimetres or introducing float noise.
    text = format(Decimal(str(value)) / Decimal(10), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if "." not in text:
        text += ".0"
    return text.replace(".", ",")


def _area_text(rows):
    area = sum(production_area_m2(row["width_mm"], row["height_mm"], row["quantity"]) for row in rows)
    return format(round_production_area(area), ".3f").replace(".", ",")


def build_manual_production_source(order):
    """Prepare the saved order for the shared production-sheet renderer."""
    rows = order.get("rows") or []
    if not rows:
        raise ValueError("Manual order has no rows")

    order_number = " ".join(order["order_number"].split())
    client = " ".join(order["client_name"].split())
    display_date = date.fromisoformat(order["order_date"]).strftime("%d/%m/%Y")
    lines = [f"Mother Sheet – {order_number}", f"Client: {client}",
             f"Date: {display_date}", "Dimensions: cm"]
    glass_headers, section_headers, row_indexes = [], [], []
    groups = OrderedDict()
    for row in rows:
        glass = " ".join((row.get("glass_type") or "Unspecified glass").split())
        groups.setdefault(glass, []).append(row)

    piece_count = 0
    for glass, members in groups.items():
        heading = f"{glass} — Area: {_area_text(members)} m²"
        glass_headers.append(heading)
        lines.append(heading)
        last_section = None
        for row in members:
            section = " ".join((row.get("section") or "").split())
            if section and section != last_section:
                heading = f"[Section {section}]"
                section_headers.append(heading)
                lines.append(heading)
            last_section = section

            width, height = (Decimal(str(row[key])) for key in ("width_mm", "height_mm"))
            quantity = row["quantity"]
            if (not all(value.is_finite() and value > 0 for value in (width, height))
                    or type(quantity) is not int or quantity <= 0):
                raise ValueError("Review invalid dimensions or quantities in the manual order before printing.")
            index = row.get("index_number")
            position = str(index) if index not in (None, "") else " ".join((row.get("position") or "").split())
            client_position = " ".join((row.get("client_position") or "").split())
            if client_position:
                position = f"{position} ({client_position})".strip()
            row_indexes.append(len(lines))
            lines.append(f"{position} – {_dimension_cm(width)} × {_dimension_cm(height)} × {quantity}")
            piece_count += quantity

    return {"text": "\n".join(lines), "glass_headers": glass_headers,
            "order_headers": list(dict.fromkeys(section_headers)), "row_line_numbers": row_indexes,
            "row_count": len(rows), "piece_count": piece_count}


def build_manual_mother_sheet_pdf(order, layout="a4_portrait"):
    groups = _print_groups(order.get("rows") or [])
    if not groups:
        raise ValueError("Manual order has no rows")
    if layout == "a4_portrait":
        return _build_single_copy(order, groups)
    if layout not in {"a4_portrait_2up", "a4_landscape_2up"}:
        raise ValueError("Unsupported Mother Sheet print layout.")
    return _render_two_copies(order, groups, layout == "a4_portrait_2up")


@pdf_operation()
def _render_two_copies(order, groups, portrait):
    width, height = A4 if portrait else landscape(A4)
    column_width = width / 2
    copy_size = (column_width, height)
    content = _fit_two_copy_sheet(order, groups, copy_size, portrait=portrait)
    slots = [fitz.Rect(0, 0, column_width, height), fitz.Rect(column_width, 0, width, height)]
    with fitz.open(stream=content, filetype="pdf") as source, fitz.open() as output:
        page = output.new_page(width=width, height=height)
        for slot in slots:
            page.show_pdf_page(slot, source, 0)
        output.set_metadata({"title": source.metadata.get("title", "Mother Sheet")})
        return output.tobytes(garbage=4, deflate=True)


_FINISHED_THICKNESS = re.compile(r"\s*\(\s*(\d+(?:[.,]\d+)?)\s*mm\s*\)$", re.IGNORECASE)
_SATIN_PANE = re.compile(r"(3/3|4(?:\s+mm)?)\s+satine?", re.IGNORECASE)


def _glass_for_print(glass):
    """Recognize a single Satin substitution on a fully specified pane."""
    finished = _FINISHED_THICKNESS.search(glass)
    end = finished.start() if finished else len(glass)
    panes = [pane.strip() for pane in glass[:end].split("+")]
    matches = [(i, match) for i, pane in enumerate(panes) if (match := _SATIN_PANE.fullmatch(pane))]
    # Leave descriptions containing other Satin qualifiers or incomplete build-ups intact.
    if len(matches) != 1 or len(re.findall(r"\bsatine?\b", glass, re.IGNORECASE)) != 1 or not all(panes):
        return glass, ""
    index, match = matches[0]
    thickness = match[1].lower()
    panes[index] = thickness
    base = " + ".join(panes)
    if finished:
        base += " " + finished[0].strip()
    return base, "3/3 Satine" if thickness == "3/3" else "4 mm Satine"


def _print_groups(rows):
    groups = {}
    for row in rows:
        glass, note = _glass_for_print(str(row.get("glass_type") or "Unspecified glass").strip())
        finished = _FINISHED_THICKNESS.search(glass)
        build = glass[:finished.start()] if finished else glass
        # An explicit mm unit on a bare 4 mm pane is equivalent to the usual shorthand.
        # Keep all other pane text, pane order, and the finished thickness in the key.
        panes = tuple(" ".join(pane.lower().split()) for pane in build.split("+"))
        key = tuple("4" if pane == "4 mm" else pane for pane in panes), finished[1] if finished else None
        group = groups.setdefault(key, (glass, {}))
        section = str(row.get("section") or "").strip()
        group[1].setdefault(section, []).append((row, note))
    return list(groups.values())


def _glass_title(glass, sections):
    area = _area_text(row for members in sections.values() for row, _ in members)
    return f"{glass} — Area: {area} m²"


def _build_single_copy(order, groups):
    page_width, page_height = A4
    margin, gutter = 30, 24
    column_width = (page_width - 2 * margin - gutter) / 2
    bottom = 40
    ink = colors.HexColor("#18212a")
    muted = colors.HexColor("#475569")
    rule = colors.HexColor("#c9d1d9")
    red = colors.HexColor("#b02025")

    def style(name, size, leading, *, bold=False, color=ink, align=0):
        return ParagraphStyle(name, fontName="Helvetica-Bold" if bold else "Helvetica",
                              fontSize=size, leading=leading, textColor=color, alignment=align)

    title_style = style("title", 19, 24, bold=True)
    meta_style = style("metadata", 11, 15, color=muted)
    glass_style = style("build-up", 11, 15, bold=True)
    section_style = style("section", 11, 15, bold=True)
    cell_style = style("cell", 11, 14)
    index_style = style("red index", 11, 14, bold=True, color=red, align=TA_RIGHT)
    qty_style = style("quantity", 11, 14, align=TA_RIGHT)
    note_style = style("note", 10.5, 14)
    label_style = style("column label", 9, 13, bold=True, color=muted)
    right_label_style = style("numeric column label", 9, 13, bold=True, color=muted, align=TA_RIGHT)
    # This leaves enough room for fractional dimensions and long saved client positions to wrap.
    widths = [38, 30, 94, 25, column_width - 187]

    def paragraph(value, fmt):
        return Paragraph(escape(str(value)), fmt)

    def measure(flowable, width=column_width):
        return flowable, flowable.wrap(width, page_height)[1]

    def table_row(values, styles, *, labels=False):
        commands = [
            ("VALIGN", (0, 0), (-1, 0), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, 0), 3),
            ("RIGHTPADDING", (0, 0), (-1, 0), 3),
            ("TOPPADDING", (0, 0), (-1, 0), 3),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
            ("LINEBELOW", (0, 0), (-1, 0), 0.65 if labels else 0.25, rule),
        ]
        cells = [paragraph(value, fmt) for value, fmt in zip(values, styles)]
        return measure(Table([cells], colWidths=widths, style=commands))

    labels = table_row(("Pos.", "Index", "Dimensions (cm)", "Qty", "Note"),
                       (label_style, right_label_style, label_style, right_label_style, label_style), labels=True)
    title = paragraph("Mother Sheet", title_style)
    order_number = str(order.get("order_number") or "")
    client = str(order.get("client_name") or "")
    saved_date = order.get("order_date")
    display_date = date.fromisoformat(saved_date).strftime("%d/%m/%Y") if saved_date else ""
    meta = paragraph(f"Client: {client}   |   Order: {order_number}   |   Date: {display_date}", meta_style)
    body_width = page_width - 2 * margin
    title_height = title.wrap(body_width, page_height)[1]
    meta_height = meta.wrap(body_width, page_height)[1]
    top = page_height - margin - title_height - meta_height - 22

    # Keep build-ups of the same finished thickness adjacent, as on the shop sheet.
    thickness_groups = {}
    for glass, sections in groups:
        finished = _FINISHED_THICKNESS.search(glass)
        thickness_groups.setdefault(finished[1] if finished else glass, []).append((glass, sections))
    builds = []
    for glass, sections in (group for family in thickness_groups.values() for group in family):
        heading = measure(paragraph(_glass_title(glass, sections), glass_style))
        blocks = []
        for section, members in sections.items():
            subheading = measure(paragraph(section, section_style)) if section else None
            items = []
            for row, note in members:
                index = row.get("index_number")
                position = row.get("client_position") or ""
                if index in (None, ""):
                    position = position or row.get("position") or ""
                    index = ""
                dimensions = f'{_dimension_cm(row["width_mm"])} × {_dimension_cm(row["height_mm"])}'
                items.append(table_row((position, index, dimensions, row["quantity"], note),
                                       (cell_style, index_style, cell_style, qty_style, note_style)))
            blocks.append((subheading, items))
        builds.append((heading, blocks))

    gap = 9
    heights = [heading[1] + labels[1] + gap +
               sum((section[1] if section else 0) + gap + sum(item[1] for item in items)
                   for section, items in blocks)
               for heading, blocks in builds]
    # Give a complete build-up the right column when the entire order fits on one page.
    split = next((i for i in range(len(builds) - 1, 0, -1)
                  if max(sum(heights[:i]), sum(heights[i:])) <= top - bottom), None)

    output = BytesIO()
    pdf = Canvas(output, pagesize=A4)
    pdf.setTitle(f"Mother Sheet – {order_number}")
    row_count = sum(len(members) for _, sections in groups for members in sections.values())
    pieces = sum(row["quantity"] for _, sections in groups for members in sections.values() for row, _ in members)
    column = 0
    y = top

    def draw_page_header():
        title.drawOn(pdf, margin, page_height - margin - title_height)
        meta.drawOn(pdf, margin, top + 22)
        pdf.setStrokeColor(rule)
        pdf.setLineWidth(0.8)
        pdf.line(margin, top + 11, page_width - margin, top + 11)
        pdf.line(page_width / 2, bottom, page_width / 2, top + 11)
        pdf.setFont("Helvetica", 9)
        pdf.setFillColor(muted)
        pdf.drawString(margin, 23, f"{row_count} rows   |   {pieces} pieces")
        pdf.drawRightString(page_width - margin, 23, f"Page {pdf.getPageNumber()}")

    def next_column():
        nonlocal column, y
        column = 1 - column
        y = top
        if column == 0:
            pdf.showPage()
            draw_page_header()

    def draw(measured):
        nonlocal y
        flowable, height = measured
        y -= height
        flowable.drawOn(pdf, margin + column * (column_width + gutter), y)

    draw_page_header()
    for i, (heading, blocks) in enumerate(builds):
        if i == split:
            next_column()
        show_build = True
        for section, items in blocks:
            show_section = True
            for item in items:
                section_height = section[1] if section and show_section else 0
                build_height = heading[1] + labels[1] if show_build else 0
                if y - (section_height + build_height + item[1] + (gap if show_section else 0)) < bottom:
                    next_column()
                    show_build = show_section = True
                if show_build:
                    draw(heading)
                    draw(labels)
                    show_build = False
                if show_section:
                    y -= gap
                    if section:
                        draw(section)
                    show_section = False
                draw(item)
        y -= gap
    pdf.save()
    return output.getvalue()


def _fit_two_copy_sheet(order, groups, copy_size, *, portrait):
    content = _build_compact_copy(order, groups, copy_size, scale=1, column_header=portrait)
    with fitz.open(stream=content, filetype="pdf") as source:
        if len(source) != 1:
            raise ValueError("This order is too long for two complete copies on one page. Choose 1 copy or try the other orientation.")
    if not portrait:
        return content

    # Use the largest scale that fits after wrapping, up to 22 pt for item text.
    low, high = 21, 42
    while low <= high:
        step = (low + high) // 2
        candidate = _build_compact_copy(order, groups, copy_size, scale=step / 20, column_header=True)
        with fitz.open(stream=candidate, filetype="pdf") as source:
            if len(source) == 1:
                content = candidate
                low = step + 1
            else:
                high = step - 1
    return content


def _build_compact_copy(order, groups, page_size, *, scale, column_header):
    order_number = str(order.get("order_number") or "")
    client = str(order.get("client_name") or "")
    saved_date = str(order.get("order_date") or "")
    display_date = date.fromisoformat(saved_date).strftime("%d/%m/%Y") if saved_date else ""
    output = BytesIO()
    doc = SimpleDocTemplate(
        output, pagesize=page_size,
        leftMargin=10 * mm, rightMargin=10 * mm, topMargin=10 * mm, bottomMargin=10 * mm,
        title=f"Mother Sheet – {order_number}", author="",
    )
    header = ParagraphStyle("header", fontName="Helvetica-Bold", fontSize=16,
                            leading=22, textColor=colors.black, spaceAfter=22, keepWithNext=True)
    heading = ParagraphStyle("glass", fontName="Helvetica-Bold", fontSize=14,
                             leading=20, textColor=colors.black, spaceAfter=12, keepWithNext=True)
    reference = ParagraphStyle("reference", fontName="Helvetica", fontSize=12,
                               leading=18, textColor=colors.black, spaceAfter=6, keepWithNext=True)
    item = ParagraphStyle("item", fontName="Helvetica", fontSize=13,
                          leading=20, textColor=colors.black, spaceAfter=3)
    for style, size, leading, after, max_scale in [
        (header, 12, 16, 12, 1.25), (heading, 11, 15, 7, 1.45),
        (reference, 10, 14, 4, 1.3), (item, 10.5, 14, 1, 2.1),
    ]:
        factor = min(scale, max_scale)
        style.fontSize = size * factor
        style.leading = leading * factor
        style.spaceAfter = after * factor
    if column_header:
        item.spaceAfter = 16 * (scale - 1) + 1

    header_text = escape(
        f"Mother Sheet – Client: {client} | Order: {order_number} | "
        f"Date: {display_date} | Dimensions: cm"
    )
    if column_header:
        header_text = "<br/>".join(map(escape, (
            "Mother Sheet", f"Client: {client}", f"Order: {order_number}",
            f"Date: {display_date}", "Dimensions: cm",
        )))
    story = [Paragraph(header_text, header)]
    for glass, sections in groups:
        if len(story) > 1:
            story.append(Spacer(1, 6 * scale * mm))
        glass_heading = escape(_glass_title(glass, sections))
        if column_header:
            glass_heading = glass_heading.replace(" — Area: ", "<br/>Area: ")
        story.append(Paragraph(glass_heading, heading))
        story.append(Paragraph(escape(f"[Order {order_number} — {client}]"), reference))
        for section, members in sections.items():
            if section:
                story.append(Paragraph(escape(section), reference))
            for row, note in members:
                index = row.get("index_number")
                position = str(index if index not in (None, "") else row.get("position") or "")
                client_position = str(row.get("client_position") or "").strip()
                if client_position:
                    position += f" ({client_position})"
                dimensions = (f'{_dimension_cm(row["width_mm"])} × '
                              f'{_dimension_cm(row["height_mm"])} × {row["quantity"]}')
                formatted_dimensions = escape(dimensions)
                if column_header:
                    formatted_dimensions = formatted_dimensions.replace(" ", "&#160;")
                line = f"{escape(position)} – {formatted_dimensions}"
                if note:
                    line += f" · {escape(note)}"
                story.append(Paragraph(line, item))
    doc.build(story)
    return output.getvalue()
