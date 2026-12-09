from copy import deepcopy
import ast
from decimal import Decimal
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import fitz
import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from manual_mother_sheet import _print_groups, build_manual_mother_sheet_pdf, build_manual_production_source


def sample_order():
    order = json.loads((ROOT / "tests/fixtures/manual_eldi_grouped_sheet.json").read_text())
    order.update(client_name="REZARTI LUIS DURRES", order_number="R-26-1049", order_date="2026-11-20")
    order["rows"] = [
        dict(position="1", width_mm=310, height_mm=1448, quantity=2,
             glass_type="2 VETRI 33.1F + 22 + 4LOWE (32MM)", final_area_m2=2.520),
        dict(position="7", width_mm=310, height_mm=1488, quantity=2,
             glass_type="2 VETRI 33.1F + 22 + 4LOWE (32MM)", final_area_m2=3.000),
        dict(position="A-3", width_mm=310.125, height_mm=1405.5, quantity=3,
             glass_type="4F", final_area_m2=1.234),
    ]
    return order


def eldi_order():
    return json.loads((ROOT / "tests/fixtures/manual_eldi_20261209.json").read_text())


def long_order():
    order = json.loads((ROOT / "tests/fixtures/manual_eldi_grouped_sheet.json").read_text())
    rows = order["rows"]
    order["rows"] = [
        {**row, "index_number": row["index_number"] + copy * len(rows)}
        for copy in range(2) for row in rows
    ]
    return order


def text_spans(page):
    return [span for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", []) for span in line["spans"]]


def is_red(span):
    r, g, b = span["color"] >> 16, (span["color"] >> 8) & 255, span["color"] & 255
    return r > 140 and g < 60 and b < 60


def printed_rows(page):
    """Read back rows by their red index, using physical column and baseline."""
    spans = text_spans(page)
    middle = page.rect.width / 2
    result = []
    for index in (span for span in spans if is_red(span)):
        x, y = index["origin"]
        cells = sorted(
            (span for span in spans if (span["origin"][0] < middle) == (x < middle)
             and abs(span["origin"][1] - y) < 1),
            key=lambda span: span["origin"][0],
        )
        position = "".join(span["text"].strip() for span in cells if span["origin"][0] < x)
        values = " ".join(span["text"].strip() for span in cells if span["origin"][0] > x)
        result.append((int(index["text"]), position, values))
    return result


def dimensions_cm(row):
    def cm(mm):
        result = format((Decimal(str(mm)) / 10).normalize(), "f")
        return (result if "." in result else result + ".0").replace(".", ",")
    return f'{cm(row["width_mm"])} × {cm(row["height_mm"])}'


def assert_eldi_pdf(content):
    order = eldi_order()
    with fitz.open(stream=content, filetype="pdf") as pdf:
        assert len(pdf) == 1
        page = pdf[0]
        assert (page.rect.width, page.rect.height) == pytest.approx((595.276, 841.89), abs=0.01)
        middle = page.rect.width / 2
        left, right = [page.get_text(clip=clip) for clip in (
            fitz.Rect(0, 85, middle, page.rect.height - 40),
            fitz.Rect(middle, 85, page.rect.width, page.rect.height - 40),
        )]
        assert [line.split(" — ")[0] for line in left.splitlines() if "Area:" in line] == [
            "3/3 + 4 Termik (25 mm)", "3/3 + 3/3 Termik (25 mm)",
        ]
        assert [line.split(" — ")[0] for line in right.splitlines() if "Area:" in line] == [
            "3/3 + 4 + 4 Termik (40 mm)",
        ]
        assert [line for line in left.splitlines() if line in {"Arditi 70", "Berdaku", "Arditi Golden", "Arditi 82"}] == [
            "Arditi 70", "Berdaku", "Arditi Golden",
        ]
        assert [line for line in right.splitlines() if line in {"Arditi 70", "Berdaku", "Arditi Golden", "Arditi 82"}] == [
            "Arditi 82",
        ]
        assert any(item[0] == "l" and abs(item[1].x - middle) < 0.1 and item[1].x == item[2].x
                   for drawing in page.get_drawings() for item in drawing["items"])
        rows = printed_rows(page)
        assert len(rows) == len({index for index, _, _ in rows}) == 33
        sections = ["Arditi 70", "Berdaku", "Arditi Golden", "Arditi 82"]
        expected = []
        for section in sections:
            for row in order["rows"]:
                if row["section"] != section:
                    continue
                index = row["index_number"]
                note = ""
                if index in {8, 9, 10}:
                    note = " 4 mm Satine"
                elif index in {17, 18, 19, 26, 27, 29}:
                    note = " 3/3 Satine"
                expected.append((index, row["client_position"], f'{dimensions_cm(row)} {row["quantity"]}{note}'))
        assert rows == expected
        assert sum(int(values.split()[3]) for _, _, values in rows) == 63
        assert "63 pieces" in page.get_text()
        assert page.get_text().count("Satine") == 9


def test_eldi_matches_saved_rows_and_shop_sheet_columns():
    order = eldi_order()
    before = deepcopy(order)
    assert_eldi_pdf(build_manual_mother_sheet_pdf(order))
    assert order == before


def test_satin_grouping_preserves_ordered_panes_and_keeps_uncertain_descriptions():
    descriptions = [
        "3/3 + 4 + 4 Termik (40 mm)",
        "3/3+4 mm Satine+4 Termik(40MM)",
        "3/3 Satin + 4 + 4 Termik (40 mm)",
        "3/3 Satin + 4 + 4 Termik (41 mm)",
        "4 + 3/3 Satin + 4 Termik (40 mm)",
        "3/3 + 4 + 4 Termik extra (40 mm)",
        "3/3 + 4 Satin Etched + 4 Termik (40 mm)",
        "3/3 Satin + 4 Satin + 4 Termik (40 mm)",
        "3/3 + Satin + 4 Termik (40 mm)",
    ]
    rows = [{"glass_type": glass, "section": "Saved section", "index_number": i}
            for i, glass in enumerate(descriptions)]
    groups = _print_groups(rows)
    assert [glass for glass, _ in groups] == [
        descriptions[0], "3/3 + 4 + 4 Termik (41 mm)", "4 + 3/3 + 4 Termik (40 mm)", *descriptions[5:],
    ]
    assert groups[0][1]["Saved section"] == [
        (rows[0], ""), (rows[1], "4 mm Satine"), (rows[2], "3/3 Satine"),
    ]
    assert all(sections["Saved section"][0][1] == "" for _, sections in groups[3:])


def test_manual_mother_sheet_keeps_production_area_and_fractional_dimensions():
    order = sample_order()
    before = deepcopy(order)
    pdf = fitz.open(stream=build_manual_mother_sheet_pdf(order), filetype="pdf")
    text = " ".join(pdf[0].get_text().split())
    assert "Mother Sheet Client: REZARTI LUIS DURRES" in text
    assert "Order: R-26-1049 | Date: 20/11/2026" in text
    expected_headers = ["2 VETRI 33.1F + 22 + 4LOWE (32MM) — Area: 1,820 m²", "4F — Area: 1,308 m²"]
    assert build_manual_production_source(order)["glass_headers"] == expected_headers
    assert all(heading in text for heading in expected_headers)
    lines = ["1 31,0 × 144,8 2", "7 31,0 × 148,8 2", "A-3 31,0125 × 140,55 3"]
    assert all(line in text for line in lines)
    assert [text.index(line) for line in lines] == sorted(text.index(line) for line in lines)
    assert all("Bold" in span["font"] for span in text_spans(pdf[0])
               if "Area:" in span["text"] or "Mother Sheet" in span["text"])
    assert order == before


def test_long_order_paginates_with_headings_and_every_row_at_full_size():
    order = long_order()
    before = deepcopy(order)
    pdf = fitz.open(stream=build_manual_mother_sheet_pdf(order), filetype="pdf")
    assert len(pdf) > 1
    actual = [row for page in pdf for row in printed_rows(page)]
    assert len(actual) == len(order["rows"])
    saved = {row["index_number"]: row for row in order["rows"]}
    assert {index for index, _, _ in actual} == set(saved)
    for index, position, values in actual:
        row = saved[index]
        assert position == row["client_position"]
        note = " 4 mm Satine" if row["glass_type"].startswith("4 mm satin +") else ""
        assert values == f'{dimensions_cm(row)} {row["quantity"]}{note}'
    for page in pdf:
        middle = page.rect.width / 2
        for left, right in [(0, middle), (middle, page.rect.width)]:
            spans = [span for span in text_spans(page) if left <= span["origin"][0] < right
                     and 100 < span["origin"][1] < page.rect.height - 40]
            if not spans:
                continue
            assert "Area:" in spans[0]["text"]
            assert any(span["text"].startswith("K.") for span in spans)
            assert all(left <= span["bbox"][0] < span["bbox"][2] < right for span in spans)
            assert all(span["size"] >= 10 for span in spans if is_red(span))
            for i, span in enumerate(spans):
                if span["text"].startswith("K."):
                    following = next(s for s in spans[i + 1:] if is_red(s) or s["text"].startswith("K."))
                    assert is_red(following)
    assert order == before


@pytest.mark.parametrize("client_position", ["P-12", "", None])
def test_saved_client_position_is_beside_original_index(client_position):
    order = sample_order()
    order["rows"][0].update(position="P-12 13", index_number=13, client_position=client_position)
    before = deepcopy(order)
    pdf = fitz.open(stream=build_manual_mother_sheet_pdf(order), filetype="pdf")
    text = " ".join(pdf[0].get_text().split())
    assert printed_rows(pdf[0]) == [(13, client_position or "", "31,0 × 144,8 2")]
    assert "7 31,0 × 148,8 2" in text  # Rows without indexes retain their saved position.
    assert order == before


def test_print_route_is_read_only_and_independent_of_processing_and_grouping():
    order = sample_order()
    before = deepcopy(order)
    app = FastAPI()
    env = dict(app=app, HTTPException=HTTPException, Response=Response,
               build_manual_mother_sheet_pdf=build_manual_mother_sheet_pdf,
               db_module=SimpleNamespace(get_manual_order=lambda _id: order))
    tree = ast.parse((ROOT / "backend/app.py").read_text())
    route = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "preview_manual_mother_sheet")
    exec(compile(ast.Module(body=[route], type_ignores=[]), "app.py", "exec"), env)
    client = TestClient(app)
    response = client.get("/manual-orders/1/mother-sheet.pdf?group_dimensions=true")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline;")
    assert "7 31,0" in " ".join(fitz.open(stream=response.content, filetype="pdf")[0].get_text().split())
    for layout in ["a4_portrait_2up", "a4_landscape_2up"]:
        two_up = client.get(f"/manual-orders/1/mother-sheet.pdf?layout={layout}")
        assert two_up.status_code == 200
        assert two_up.headers["X-Manual-Mother-Sheet-Layout"] == layout
        pdf = fitz.open(stream=two_up.content, filetype="pdf")
        assert len(pdf) == 1 and pdf[0].get_text().count("Mother Sheet") == 2
    assert client.get("/manual-orders/1/mother-sheet.pdf?layout=invalid").status_code == 400
    assert order == before
    order["status"] = "draft"
    assert client.get("/manual-orders/1/mother-sheet.pdf").status_code == 400
    env["db_module"].get_manual_order = lambda _id: None
    assert client.get("/manual-orders/1/mother-sheet.pdf").status_code == 404


def test_empty_order_rejected():
    with pytest.raises(ValueError, match="no rows"):
        build_manual_mother_sheet_pdf({"rows": []})


@pytest.mark.parametrize("layout", ["a4_portrait_2up", "a4_landscape_2up"])
@pytest.mark.parametrize("row_count", [3, 12, 19])
def test_two_complete_identical_copies_fit_in_separate_halves(layout, row_count):
    order = sample_order()
    if row_count > 3:
        order["rows"] = [
            {**order["rows"][0 if row_count == 12 or i % 3 else 2],
             "position": str(i), "index_number": i, "client_position": "P-12" if i == 1 else ""}
            for i in range(1, row_count + 1)
        ]
    before = deepcopy(order)
    pdf = fitz.open(stream=build_manual_mother_sheet_pdf(order, layout), filetype="pdf")
    assert len(pdf) == 1
    page = pdf[0]
    w, h = page.rect.width, page.rect.height
    assert (w > h) == (layout == "a4_landscape_2up")
    slots = [fitz.Rect(0, 0, w/2, h), fitz.Rect(w/2, 0, w, h)]
    texts = [" ".join(page.get_text(clip=slot).split()) for slot in slots]
    assert texts[0] == texts[1]
    assert texts[0].count("Mother Sheet") == 1
    assert "Date: 20/11/2026" in texts[0] and "Dimensions: cm" in texts[0]
    if row_count == 12:
        assert "1 (P-12) – 31,0 × 144,8 × 2" in texts[0]
        assert "12 – 31,0 × 144,8 × 2" in texts[0]
        assert "Area: 10,773 m²" in texts[0]
    elif row_count == 19:
        for row in order["rows"]:
            width, height, quantity = (
                "31,0125", "140,55", 3
            ) if row["glass_type"] == "4F" else ("31,0", "144,8", 2)
            index = row["index_number"]
            position = "1 (P-12)" if index == 1 else str(index)
            assert f"{position} – {width} × {height} × {quantity}" in texts[0]
    else:
        assert "Area: 1,820 m²" in texts[0]
        assert "4F" in texts[0] and "Area: 1,308 m²" in texts[0]
        assert "A-3 – 31,0125 × 140,55 × 3" in texts[0]
    # Every text span is fully inside one half, with readable type.
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                assert any(slot.contains(fitz.Rect(span["bbox"])) for slot in slots)
                assert span["size"] >= 10
                assert span["color"] == 0
    if layout == "a4_portrait_2up" and row_count in (12, 19):
        assert max(block[3] for block in page.get_text("blocks")) > h * 0.85
    assert order == before


@pytest.mark.parametrize("layout", ["a4_portrait_2up", "a4_landscape_2up"])
def test_oversized_order_rejected_instead_of_clipped_or_split_copies(layout):
    order = sample_order()
    order["rows"] = [{**order["rows"][0], "position": str(i)} for i in range(100)]
    before = deepcopy(order)
    with pytest.raises(ValueError, match="too long for two complete copies"):
        build_manual_mother_sheet_pdf(order, layout)
    assert order == before
    assert len(fitz.open(stream=build_manual_mother_sheet_pdf(order), filetype="pdf")) > 1
