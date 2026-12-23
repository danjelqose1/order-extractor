import base64
import importlib
import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import fitz
import pytest
from fastapi.testclient import TestClient
from platform_access_support import sign_in

WARM = "33.1F + 18 CALDO + 4 LOWE"
PLAIN = "33.1F + 18 + 4 LOWE"


def fixture_pdf(labels, rotation=0, scan=False):
    doc = fitz.open()
    for page_labels in labels:
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 95), "ORDINE DI VETRO", fontsize=14)
        page.insert_text((60, 170), "TIPO DI VETRO")
        page.draw_line((60, 175), (535, 175))
        for i, label in enumerate(page_labels):
            y = 190 + 130 * i
            page.insert_text((60, y), label, fontsize=9)
            for j in range(4):
                page.insert_text(
                    (240, y + 20 * j),
                    f"R-26-1179/{j+1}              667 x 932                  1                0,620",
                    fontsize=9,
                )
                page.draw_line((235, y + 4 + 20 * j), (535, y + 4 + 20 * j), width=0.4)
        if scan:
            image = page.get_pixmap().tobytes()
            page = doc.new_page()
            page.insert_image(page.rect, stream=image)
            doc.delete_page(-2)
            page = doc[-1]
        page.set_rotation(rotation)
    return doc.tobytes()


def seed(db, labels=((WARM,),), rotation=0, scan=False):
    data = fixture_pdf(labels, rotation, scan)
    rows = [
        dict(
            type=label,
            quantity=1,
            dimension="1000x1000",
            area=7.15,
            order_number="R-26-1179",
            position=str(i + 1),
        )
        for i, label in enumerate(sum(map(list, labels), []))
    ]
    result = db.insert_extraction_with_rows(
        source="pdf",
        rows=rows,
        raw_input="data:application/pdf;base64," + base64.b64encode(data).decode(),
        prepared_text="",
        llm_output_json=json.dumps(
            {"_meta": {"declared_area": len(rows) * 7.15, "declared_units": len(rows)}}
        ),
        model_used="test",
        hash_value=None,
        client_name="Test Keli",
    )
    return f'/orders/{result["order_id"]}/smart-pdf', data


@pytest.fixture
def platform(browser_access, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    monkeypatch.setenv("ORDER_EXTRACTOR_MCP_ENABLED", "false")
    for name in ("db", "app"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("app")
    with TestClient(module.app) as client:
        sign_in(client)
        from smart_invoice_qa_server import sample_rates

        assert (
            client.post(
                "/api/smart-pdf/keli-prices", json={"sheet": sample_rates()}
            ).json()["verified"]
            == 27
        )
        yield client, module.db_module


def draft(info):
    return dict(
        version=info["version"],
        entries=[dict(rate="5800", place=p) for p in info["places"]],
        checked=True,
    )


def test_workflow(platform):
    client, db = platform
    url, original = seed(db)
    before = client.get(url.split("/smart")[0]).json()
    info = client.get(url).json()
    assert info["groups"][0]["rates"] == {}
    assert info["places"][0]["x"] == 60
    payload = draft(info)
    entry = payload["entries"][0]
    entry["remember"] = "all"
    preview = client.post(url + "/preview", json=payload).json()
    assert preview["labels"] == ["7.15 × 5800 = 41470"], preview
    token = preview["id"]
    assert client.get(url + "/file/" + token).status_code == 404
    page = client.get(url + "/page/1?version=x&token=" + token).content
    with ThreadPoolExecutor(2) as pool:
        assert all(
            r.status_code == 200
            for r in pool.map(lambda _: client.post(url + "/save/" + token), range(2))
        )
    assert len(client.get(url + "/history").json()) == 1
    assert client.get("/orders?year=all").json()["items"][0]["has_priced_pdf"]
    pdf = client.get(url + "/file/" + token).content
    doc = fitz.open(stream=pdf, filetype="pdf")
    assert doc[0].get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes() == page
    assert preview["labels"][0] in doc[0].get_text()
    assert doc[0].rect == fitz.Rect(0, 0, 595, 842)
    assert client.get(url.split("/smart")[0]).json() == before
    assert base64.b64decode(before["extraction"]["raw_input"].split(",")[1]) == original
    assert client.get(url).json()["groups"][0]["rates"] == {"all": "5800"}
    entry.update(rate="5300", override="3.025")
    revised = client.post(url + "/preview", json=payload).json()
    assert revised["total"] == "16033"
    assert client.post(url + "/save/" + revised["id"]).status_code == 409
    entry.update(previous="5800")
    payload.update(rounding="0.01")
    revised = client.post(url + "/preview", json=payload).json()
    assert revised["total"] == "16032.5"
    assert client.post(url + "/save/" + revised["id"]).is_success
    assert client.post(url + "/generate?prefer_saved=true").json() == {
        "saved_id": revised["id"]
    }
    assert client.get(url).json()["groups"][0]["rates"]["all"] == "5300"
    assert client.get(url + "/file/" + token).content == pdf
    other, _ = seed(db, [[PLAIN]])
    assert client.get(other).json()["groups"][0]["rates"] == {}
    assert client.get(other + "/file/" + token).status_code == 404
    assert client.post(other + "/save/" + token).status_code == 404
    client.headers.clear()
    assert client.get(url + "/file/" + token).status_code == 401


@pytest.mark.parametrize("labels", [[[WARM, PLAIN]], [[WARM], [PLAIN]]])
def test_groups(platform, labels):
    c, db = platform
    url, _ = seed(db, labels)
    info = c.get(url).json()
    d = draft(info)
    assert d["entries"][1]["place"]["page"] == len(labels)
    d.update(summary=dict(page=1, x=60, y=650), adjustment="-100")
    assert c.post(url + "/preview", json=d).json()["total"] == "82840"
    for invalid in [
        d["entries"][0]["place"],
        dict(page=1, x=60, y=84),
        dict(page=1, x=580, y=600),
        None,
    ]:
        d["summary"] = invalid
        assert c.post(url + "/preview", json=d).status_code == 422


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_scans(platform, angle, monkeypatch):
    import smart_pdf

    c, db = platform
    url, _ = seed(db, rotation=angle, scan=True)
    info = c.get(url).json()
    assert info["places"] == [None]
    monkeypatch.setattr(smart_pdf, "vision", lambda *args: 1 / 0)
    assert c.post(url + "/assist/1?version=" + info["version"]).json() == {}
    d = draft(info)
    d["entries"][0]["place"] = dict(page=1, x=280, y=400)
    token = c.post(url + "/preview", json=d).json()["id"]
    c.post(url + "/save/" + token)
    doc = fitz.open(stream=c.get(url + "/file/" + token).content, filetype="pdf")
    page = doc[0]
    assert page.rotation == angle
    rect = page.search_for("41470")[0] * page.rotation_matrix
    assert rect.contains(fitz.Point(rect.x0 + 1, 405)) and 300 < rect.x0 < 425


def test_reference_template_and_normalization(platform):
    import smart_invoice as si
    import smart_pdf

    assert si.normalize(WARM) == si.normalize("33.1f+18warm-edge + 4low-e")
    assert (
        len(
            {
                si.normalize(s)
                for s in [
                    WARM,
                    PLAIN,
                    WARM.replace("18", "16"),
                    WARM.replace("33.1F", "33.2F"),
                    WARM.replace("LOWE", "SUN"),
                ]
            }
        )
        == 5
    )
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((220, 100), "POSIZIONE")
    p.insert_text((450, 100), "PEZZI")
    for i, s in enumerate((WARM, PLAIN)):
        y = 120 + 130 * i
        p.insert_text((50, y), "2 VETRI " + s, fontsize=9)
        p.insert_text((50, y + 10), "(28MM)", fontsize=9)
        p.insert_text((380, y + 92), ["m2 11 7,150", "m2 3 3,020"][i])
    p.insert_text((380, 370), "Totale 14 10,170")
    order = {
        "rows": [
            dict(type=WARM, quantity=11, dimension="1000x1000", area=7.16),
            dict(type=PLAIN, quantity=3, dimension="1000x1000", area=3.01),
        ]
    }
    groups, warnings = si.groups_for(order, doc.tobytes())
    assert [g["area"] for g in groups] == ["7.15", "3.02"]
    assert warnings
    _, places = smart_pdf.suggest(doc, groups, si.normalize)
    assert all(p["x"] == 50 for p in places)


def test_customer_review_and_stale_source(platform):
    c, db = platform
    url, _ = seed(db)
    info = c.get(url).json()
    d = draft(info)
    d["entries"][0].update(remember="customer", rate="", display_area="999")
    assert c.post(url + "/preview", json=d).status_code == 422
    d["entries"][0]["rate"] = "5800"
    d["checked"] = False
    assert c.post(url + "/preview", json=d).status_code == 422
    d["checked"] = True
    result = c.post(url + "/preview", json=d).json()
    assert result["total"] == "41470"
    assert c.post(url + "/save/" + result["id"]).is_success
    assert c.get(url).json()["groups"][0]["rates"] == {"customer": "5800"}
    with db.get_session() as s:
        s.get(db.Order, 1).client_name = "Other customer"
    assert c.get(url).json()["groups"][0]["rates"] == {}
    assert c.post(url + "/preview", json=d).status_code == 409
    with db.get_session() as s:
        s.get(db.Order, 1).extraction.raw_input = "unavailable"
    assert c.get(url).status_code == 404
    assert c.get(url + "/file/" + result["id"]).is_success


def test_isolated_factory_database(platform, monkeypatch, tmp_path):
    c, db = platform
    url, _ = seed(db)
    d = draft(c.get(url).json())
    d["entries"][0]["remember"] = "all"
    token = c.post(url + "/preview", json=d).json()["id"]
    assert c.post(url + "/save/" + token).is_success
    monkeypatch.setenv("DB_DIR", str(tmp_path / "second-factory"))
    for name in ("db", "app"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    second = importlib.import_module("app")
    with TestClient(second.app) as other:
        sign_in(other)
        assert seed(second.db_module)[0] == url
        assert other.get(url + "/file/" + token).status_code == 404
        assert other.get(url).json()["groups"][0]["rates"] == {}
        assert other.get(url + "/history").json() == []


def test_ai_suggestions_are_untrusted(platform, monkeypatch):
    import smart_pdf

    c, db = platform
    url, _ = seed(db, scan=True)
    version = c.get(url).json()["version"]
    route = url + "/assist/1?version=" + version

    def suggest(x, y, confidence):
        monkeypatch.setattr(
            smart_pdf,
            "vision",
            lambda *args: [dict(index=0, x=x, y=y, confidence=confidence, rate=5000)],
        )
        return c.post(route).json()

    assert not suggest(0.1, 0.1, 0.99)
    assert not suggest(0.1, 0.5, 0.35)
    assert not suggest(2, 0.5, 0.99)
    assert suggest(0.1, 0.5, 0.99) == {
        "0": dict(x=60, y=421, size=12, page=1, review="")
    }


def test_manual_order_deletion_cannot_remove_pdf(platform):
    client, db = platform
    url, _ = seed(db)
    token = client.post(url + "/preview", json=draft(client.get(url).json())).json()[
        "id"
    ]
    assert client.post(url + "/save/" + token).is_success
    with db.get_session() as session:
        session.add(
            db.ManualOrder(
                id=1, client_name="Manual", order_number="M1", order_date="2026-12-17"
            )
        )
    assert db.delete_manual_order(1)
    assert client.get(url + "/file/" + token).is_success
    assert db.delete_order(1)
    with db.read_session() as session:
        assert session.get(db.PricedPDF, token) is None


def test_automatic_keli_print_ready(platform, monkeypatch):
    import smart_pdf
    from smart_invoice_qa_server import seed_reference

    c, db = platform
    seed_reference(db)
    url = "/orders/1/smart-pdf"
    seen = []

    def vision(png, groups):
        seen.append(groups)
        return [
            dict(index=0, x=0.10, y=0.42, size=14, confidence=0.98, review="", price=1)
        ]

    monkeypatch.setattr(smart_pdf, "vision", vision)
    auto = c.post(url + "/generate").json()
    assert seen and seen[0][0]["candidate"]["page"] == 1
    assert "rates" not in seen[0][0]
    assert not auto["warnings"] and not auto["missing"]
    assert auto["ai_placed"] == []
    # Immediately below the wrapped (28MM) line, far above the subtotal.
    assert auto["places"] == [dict(page=1, x=52, y=347, size=18)]
    assert auto["result"]["labels"] == ["7.15 × 5800 = 41470"]
    token = auto["result"]["id"]
    with monkeypatch.context() as patch:
        patch.setattr(smart_pdf, "suggest", lambda *args: pytest.fail("cached layout rendered again"))
        reused = c.post(url + "/generate").json()
    assert reused["result"]["id"] == token
    assert reused["pages"] == auto["pages"]
    assert len(seen) == 1
    assert c.post(url + "/save/" + token).is_success
    pdf = fitz.open(stream=c.get(url + "/file/" + token).content, filetype="pdf")
    spans = [
        s
        for block in pdf[0].get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for s in line["spans"]
    ]
    assert any("41470" in s["text"] and s["size"] == 18 for s in spans)


def test_enhanced_requires_current_source(platform, monkeypatch):
    import smart_pdf
    from smart_invoice_qa_server import seed_reference

    c, db = platform
    seed_reference(db)
    monkeypatch.setattr(smart_pdf, "assist", lambda *args, **kwargs: None)
    url = "/orders/1/smart-pdf"
    direct = url + "/generate?prefer_saved=true"
    token = c.post(direct).json()["result"]["id"]
    assert c.post(url + "/save/" + token).is_success
    assert c.post(direct).json() == {"saved_id": token}
    with db.get_session() as session:
        session.get(db.Order, 1).client_name = "Changed order"
    assert c.post(direct).json()["result"]["id"] != token
    assert len(c.get(url + "/history").json()) == 1


def test_auto_review_and_outage(platform, monkeypatch):
    import smart_pdf
    from smart_invoice_qa_server import seed_reference

    c, db = platform
    seed_reference(db)
    url = "/orders/1/smart-pdf/generate"
    monkeypatch.setattr(smart_pdf, "vision", lambda *args: 1 / 0)
    assert c.post(url).json()["result"]["total"] == "41470"
    monkeypatch.setattr(
        smart_pdf,
        "vision",
        lambda *args: [
            dict(
                index=0,
                x=0.1,
                y=0.42,
                size=11,
                confidence=0.98,
                review="Spacer unclear",
            )
        ],
    )
    result = c.post(url).json()
    assert "result" not in result and "Spacer unclear" in result["warnings"][0]
    other, _ = seed(db)
    monkeypatch.setattr(smart_pdf, "vision", lambda *args: [])
    unresolved = c.post(other + "/generate").json()
    assert not unresolved["groups"][0]["rates"]
    assert "ALL/m²" in unresolved["missing"][0] and "result" not in unresolved


def test_keli_price_sheet(platform):
    import keli_prices
    from smart_invoice import normalize

    c, db = platform
    assert len(keli_prices.THICKNESS) == 26
    assert keli_prices.THICKNESS["4F+20+4SANT"] == 28
    assert keli_prices.THICKNESS["33.1SANT+14+33.1LOWE"] == 28
    assert normalize("33santinat + 14 + 33lowe") == "33.1SANT+14+33.1LOWE"
    assert (
        normalize("3/3 F + 18 CALDO + 4 Low-E")
        == normalize("3/3.1F+18CALDO+4LOWE")
        == normalize(WARM)
    )
    labels = []
    expected = []
    for glass, mm in keli_prices.THICKNESS.items():
        rate = 5500 if glass == "33.1F+18+4LOWE" else 1234
        left, spacer, right = glass.split("+")
        for warm in (False, True):
            labels.append(
                f"2 VETRI {left} + {spacer}{'CALDO' if warm else ''} + {right} ({mm}MM)"
            )
            expected.append(str(rate + 300 * warm))
    labels += ["33.2F+18+4LOWE", "33.1F+18+4LOWE(30MM)", "33.1F+18ARGON+4LOWE"]
    url, _ = seed(db, [labels[i : i + 4] for i in range(0, len(labels), 4)])
    with db.get_session() as s:
        s.get(db.Order, 1).client_name = "KELI"
    groups = c.get(url).json()["groups"]
    assert [g["rates"].get("customer") for g in groups] == expected + [None] * 3
    with db.get_session() as s:
        s.get(db.SmartPrice, ("33.1F+18+4LOWE", "keli")).rate = "5555"
    db.init_db()
    from smart_invoice_qa_server import sample_rates

    result = c.post("/api/smart-pdf/keli-prices", json={"sheet": sample_rates()}).json()
    assert result == {"added": 0, "verified": 26, "conflicts": ["33.1F+18+4LOWE"]}
    groups = c.get(url).json()["groups"]
    assert [g["rates"]["customer"] for g in groups[12:14]] == ["5555", "5855"]


def test_auto_multiple_groups_and_summary(platform, monkeypatch):
    import smart_pdf

    c, db = platform
    url, _ = seed(db, [[WARM], [PLAIN]])
    with db.get_session() as s:
        order = s.get(db.Order, 1)
        order.source_metadata = json.dumps({"document_format": "KELI"})
        for row in order.rows:
            row.dimension = "7150x1000"
    monkeypatch.setattr(smart_pdf, "vision", lambda *args: [])
    result = c.post(url + "/generate").json()
    assert result["result"]["total"] == "80795"
    assert [p["page"] for p in result["places"]] == [1, 2]
    assert result["summary"]["page"] == 2


def test_missing_assembly_uses_components_and_unknown_supplement_requires_input(
    platform, monkeypatch
):
    import smart_pdf
    from smart_invoice_qa_server import seed_reference

    c, db = platform
    seed_reference(db)
    with db.get_session() as session:
        session.delete(session.get(db.SmartPrice, ("33.1F+18+4LOWE", "keli")))
    monkeypatch.setattr(smart_pdf, "vision", lambda *args: [])
    url = "/orders/1/smart-pdf"
    info = c.post(url + "/generate").json()
    assert info["groups"][0]["component_prices"] == ["2500", "800", "2000", "300"]
    assert info["result"]["total"] == "40040"
    with db.get_session() as session:
        session.delete(session.get(db.SmartPrice, ("CALDO", "keli")))
    assert c.post(url + "/save/" + info["result"]["id"]).status_code == 409
    info = c.post(url + "/generate").json()
    assert len(info["missing"]) == 1 and "ALL/m²" in info["missing"][0]
    assert info["places"][0] and not info["warnings"] and "result" not in info
    answer = draft(info)
    answer["checked"] = False
    result = c.post(url + "/preview", json=answer).json()
    assert result["total"] == "41470"


def test_automatic_image_letterhead(platform, monkeypatch):
    import smart_pdf

    c, db = platform
    url, _ = seed(db, [["2 VETRI 33.1F +14+ 33.1LOWE (28MM)"]])
    with db.get_session() as session:
        order = session.get(db.Order, 1)
        row = order.rows[0]
        row.dimension, row.quantity, row.area = "256x1010", 2, 0.52
        order.extraction.llm_output_json = json.dumps(
            {"_meta": {"declared_area": 0.52, "declared_units": 2}}
        )
    monkeypatch.setattr(smart_pdf, "vision", lambda *args: [])
    seen = []

    def read(png, groups, prompt, timeout):
        assert png.startswith(b"\x89PNG") and groups == {}
        seen.append(prompt)
        return dict(logo="KELI", domain="www.keliwindows.com", rate=999)

    monkeypatch.setattr(smart_pdf, "_read_image", read)
    assert not c.get(url).json()["groups"][0]["rates"]
    info = c.post(url + "/generate").json()
    assert info["groups"][0]["rates"] == {"customer": "1234"}
    assert not info["missing"]
    assert c.get(url).json()["version"] == info["version"]
    assert c.post(url + "/save/" + info["result"]["id"]).is_success
    assert len(seen) == 1

    other, _ = seed(db)
    for header in [
        {},
        {"logo": "KELI", "domain": "notkeliwindows.com"},
        {"logo": "Other", "domain": "keliwindows.com"},
    ]:
        monkeypatch.setattr(smart_pdf, "read_letterhead", lambda data: header)
        assert not c.post(other + "/generate").json()["groups"][0]["rates"]


def test_short_glass_section_keeps_subtotal(platform, monkeypatch):
    import smart_pdf, smart_invoice

    monkeypatch.setattr(smart_pdf, "assist", lambda *args, **kwargs: None)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((228, 300), "POSIZIONE")
    page.insert_text((42, 320), "2 VETRI 4F +20+ 4LOWE", fontsize=9)
    page.draw_line((42, 343), (550, 343))
    anchor = dict(page=1, x=42, y=355, size=18)
    group = dict(key="4F+20+4LOWE", anchor=anchor)
    info = dict(groups=[group], places=[None], pages=[[595, 842]])
    smart_pdf.automatic_layout(
        doc.tobytes(), info, ["0.77 × 4321 = 3327"], smart_invoice.normalize
    )
    assert info["places"] == [anchor]


def test_sol_multi_group_columns(platform, monkeypatch):
    import smart_pdf, smart_invoice, llm
    from unittest.mock import Mock

    client = Mock()
    monkeypatch.setattr(llm, "get_client", lambda: client)
    create = client.with_options.return_value.responses.create
    create.return_value.output_text = json.dumps(
        {"spots": [dict(index=0, x=0.07, y=0.64, size=18, confidence=0.99, review="")]}
    )
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((42, 300), "TIPO DI VETRO")
    page.insert_text((228, 300), "POSIZIONE")
    page.insert_text((480, 300), "PEZZI")
    groups = []
    for label, y, subtotal in [
        ("4F +20+ 4LOWE", 320, 462),
        ("4SANT +20+ 4LOWE", 480, 535),
    ]:
        glass = "2 VETRI " + label + " (28MM)"
        page.insert_text((42, y), glass, fontsize=9)
        page.draw_line((42, subtotal - 10), (550, subtotal - 10))
        page.insert_text((440, subtotal), "m2 1 1,000", fontsize=10)
        groups.append(
            dict(
                glass=glass,
                key=smart_invoice.normalize(glass),
                pieces=1,
                area="1",
                page=1,
                anchor=dict(page=1, x=42, y=subtotal, size=18),
            )
        )
    data = doc.tobytes()
    info = dict(groups=groups, places=[None, None], pages=[[595, 842]])
    labels = ["8.88 × 1234 = 10958", "0.77 × 4321 = 3327", "Total 14285 ALL"]
    smart_pdf.automatic_layout(data, info, labels, smart_invoice.normalize)
    assert create.call_args.kwargs["model"] == "gpt-6.2-sol"
    assert create.call_args.kwargs["store"] is False
    first, second = info["places"]
    assert 330 <= first["y"] <= 340 and 490 <= second["y"] <= 500
    assert first["x"] == second["x"] == 42
    assert first["size"] == second["size"] == 18
    pdf = smart_pdf.annotate(
        data,
        list(
            zip(
                labels,
                [smart_invoice.Place(**p) for p in [first, second, info["summary"]]],
            )
        ),
    )
    assert all(s in fitz.open(stream=pdf, filetype="pdf")[0].get_text() for s in labels)


def test_keli_missing_combinations(platform):
    c, db = platform
    labels = [
        "2 VETRI 4 Satinato +20+ 4LOWE (28MM)",
        "4SANT + 20 CALDO + 4LOWE",
        "33.1F + 18 + 4SANT",
        "33.1F + 20 CALDO + 4SANT",
        "4F+6+4F (14MM)",
        "3 VETRI 4F+12CALDO+4F+12CALDO+4F (36MM)",
        "4F+11+4F",
        "4F+12+4LOWE (28MM)",
        "4F+18+6F",
        "3 VETRI 4F+20+4LOWE",
    ]
    url, _ = seed(db, [labels[i : i + 3] for i in range(0, len(labels), 3)])
    assert not any(g["rates"] for g in c.get(url).json()["groups"])
    with db.get_session() as session:
        session.get(db.Order, 1).client_name = "KELI"
    groups = c.get(url).json()["groups"]
    assert [g["rates"].get("customer") for g in groups] == [
        "4900",
        "5200",
        "1234",
        "1534",
        "2500",
        "4600",
        None,
        None,
        None,
        None,
    ]
    assert groups[0]["component_prices"] == ["2000", "900", "2000"]
    assert "component_prices" not in groups[2]
    with db.get_session() as session:
        session.add(db.SmartPrice(customer="keli", glass="4SANT+20+4LOWE", rate="1111"))
    updated = c.get(url).json()["groups"]
    assert [g["rates"]["customer"] for g in updated[:2]] == ["1111", "1411"]


def test_approved_spacer_revision_prices_saved_build(platform, monkeypatch):
    import smart_pdf
    from smart_invoice_qa_server import seed_reference

    c, db = platform
    seed_reference(db)
    url = "/orders/1/smart-pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((228, 300), "POSIZIONE")
    page.insert_text((480, 300), "PEZZI")
    page.insert_text((42, 320), "3 VETRI 33.1F +14+ 4F +16+ 4LOWE", fontsize=9)
    page.insert_text((42, 332), "(44MM)", fontsize=9)
    page.insert_text((420, 425), "m2 11 7,150")
    page.insert_text((420, 449), "Totale 11 7,150")
    original = doc.tobytes()
    revised = "3 VETRI 33.1F +14+ 4F +14+ 4LOWE (44MM)"
    with db.get_session() as s:
        order = s.get(db.Order, 1)
        order.extraction.raw_input = (
            "data:application/pdf;base64," + base64.b64encode(original).decode()
        )
        for row in order.rows:
            row.type = revised
        s.add(db.SmartPrice(glass="33.1F+14+4F+16+4LOWE", customer="keli", rate="9999"))
    monkeypatch.setattr(
        smart_pdf,
        "read_letterhead",
        lambda data: {"logo": "KELI", "domain": "keliwindows.com"},
    )
    seen = []

    def read(png, groups):
        seen.extend(groups)
        return []

    monkeypatch.setattr(smart_pdf, "vision", read)
    with db.get_session() as s:
        s.get(db.Order, 1).status = "approved"
    info = c.post(url + "/generate").json()
    group = info["groups"][0]
    assert group["glass"] == revised
    assert group["approved_build"] == "33.1F+14+4F+14+4LOWE"
    assert seen[0]["approved_spacers"] and "+16+" in seen[0]["glass"]
    assert group["component_prices"] == ["2500", "600", "1000", "600", "2000"]
    assert group["rates"] == {"customer": "6700"}
    assert group["remember_new"] and not info["warnings"]
    assert info["result"]["total"] == "47905"
    assert 332 < info["places"][0]["y"] < 360
    key = (group["approved_build"], "keli")
    with db.read_session() as s:
        assert not s.get(db.SmartPrice, key)
    assert c.post(url + "/save/" + info["result"]["id"]).is_success
    with db.read_session() as s:
        assert s.get(db.SmartPrice, key).rate == "6700"
        assert s.get(db.SmartPrice, ("33.1F+14+4F+16+4LOWE", "keli")).rate == "9999"
        assert s.get(db.Order, 1).rows[0].type == revised
    other, _ = seed(db, [["33,1F + 14 + 4F + 14 + 4 Low-E (42MM)"]])
    with db.get_session() as s:
        s.get(db.Order, 2).client_name = "KELI"
    reused = c.get(other).json()["groups"][0]
    assert reused["rates"] == {"customer": "6700"}
    assert "component_prices" not in reused and not reused.get("remember_new")


def test_extra_catalog_combinations(platform, monkeypatch, tmp_path):
    c, db = platform
    config = tmp_path / "components.json"
    monkeypatch.setattr(sys.modules["app"], "PRICE_CONFIG_PATH", config)
    config.write_text(
        json.dumps(
            {"glassPrices": {"6F": 1400}, "spacerPrices": {"11": {"normal": 450}}}
        )
    )
    labels = [
        "4F",
        "6F+11+4LOWE",
        "TR+14+TERMIK",
        "4 VETRI 4F+10+4F+14CALDO+4SANT+16CALDO+4LOWE",
        "6F+11+6SUN",
    ]
    url, _ = seed(db, [labels])
    with db.get_session() as s:
        s.get(db.Order, 1).client_name = "KELI"
    groups = c.get(url).json()["groups"]
    assert [g["rates"].get("customer") for g in groups] == [
        "1000",
        "3850",
        "3600",
        "8400",
        None,
    ]


def test_pdf_cleanup_and_lazy_background(platform, monkeypatch):
    import smart_pdf
    from fastapi import HTTPException

    calls = []
    shrink = fitz.TOOLS.store_shrink

    def record(percent):
        calls.append(percent)
        return shrink(percent)

    monkeypatch.setattr(fitz.TOOLS, "store_shrink", staticmethod(record))
    data = fixture_pdf([[WARM]], scan=True)
    with smart_pdf.document(data) as doc:
        page = doc[0]
        pixels = smart_pdf.background(page)
        box = fitz.Rect(60, 80, 200, 100)
        with monkeypatch.context() as patch:
            patch.setattr(smart_pdf, "raster", lambda *args: pytest.fail("unexpected render"))
            assert not smart_pdf.blank(page, pixels, box, [box])
        assert not smart_pdf.blank(page, pixels, box, [])
        assert smart_pdf.blank(page, pixels, fitz.Rect(60, 700, 200, 720), [])
    with pytest.raises(HTTPException):
        with smart_pdf.document(b"invalid"):
            pytest.fail("invalid PDF accepted")
    assert calls == [100, 100]


def test_mixed_pdf_jobs(platform, monkeypatch):
    from threading import Barrier

    import llm
    import smart_pdf
    from production_sheets import SheetRequest, SheetSource, render_sheet, _preview_images
    from smart_invoice_qa_server import seed_reference

    client, db = platform
    for _ in range(5):
        seed_reference(db)
    data = fixture_pdf([[WARM]], scan=True)
    source = SheetSource(
        text="Mother Sheet – R-26-0883\n4 FLOAT\n1 – 380 × 2250 × 2",
        glass_headers=["4 FLOAT"], order_headers=[], row_count=1, piece_count=2,
    )
    start = Barrier(21, timeout=30)
    # No external requests. All five vision waits must overlap without
    # holding the native lock, otherwise the barrier will time out.
    vision_ready = Barrier(5, timeout=20)

    def vision(*args):
        vision_ready.wait()
        return []

    monkeypatch.setattr(smart_pdf, "vision", vision)

    def run(i):
        start.wait()
        if i < 5:
            result = client.post(f"/orders/{i+1}/smart-pdf/generate").json()
            assert result["result"]["labels"] == ["7.15 × 5800 = 41470"]
        elif i < 15:
            assert llm.pdf_to_png_pages(data)[0].startswith(b"\x89PNG")
        elif i < 18:
            sheet = render_sheet(SheetRequest(source=source))
            assert _preview_images(sheet)[0].startswith("data:image/jpeg;base64,")
        else:
            assert len(client.get("/orders?year=all").json()["items"]) == 5

    with ThreadPoolExecutor(21) as pool:
        list(pool.map(run, range(21)))
    assert not vision_ready.broken
