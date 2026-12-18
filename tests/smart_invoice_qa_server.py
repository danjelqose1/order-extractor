"""Local disposable Orders API for test_smart_invoice_browser.cjs."""

import base64
import json
import os
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz
import uvicorn


def sample_rates():
    from keli_prices import THICKNESS

    rates = dict.fromkeys(THICKNESS, 1234)
    rates["33.1F+18+4LOWE"] = 5500
    return "CALDO 300\n" + "\n".join(f"{k} {v}" for k, v in rates.items())


def seed_reference(db):
    """Synthetic order with the visible dimensions and row areas of the first example."""
    sizes = (
        [(667, 932, 0.62)] * 3
        + [(682, 1202, 0.82)] * 4
        + [(682, 742, 0.51)] * 3
        + [(652, 732, 0.48)]
    )
    rows = []
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((52, 75), "TEST ORDER", fontsize=20)
    page.insert_text((400, 75), "www.keliwindows.com", fontsize=10)
    page.insert_text((245, 228), "ORDINE DI VETRO", fontsize=11)
    page.insert_text((52, 255), "CLIENTE   Factory test")
    page.insert_text((52, 271), "DOCUMENTO CORRELATO R-26-1179")
    glass = "33.1F + 18 CALDO + 4 LOWE"
    columns = [52, 226, 333, 427, 473, 520]
    for x, label in zip(
        columns, ["TIPO DI VETRO", "POSIZIONE", "DIMENSIONE", "m2", "PEZZI", "m2"]
    ):
        page.insert_text((x, 305), label, fontsize=9)
    page.draw_line((52, 309), (547, 309))
    page.insert_text((52, 322), "2 VETRI 33.1F +18CALDO+ 4LOWE", fontsize=9)
    page.insert_text((52, 334), "(28MM)", fontsize=9)
    for i, (w, h, area) in enumerate(sizes, 1):
        y = 300 + 22 * i
        pos = f"R-26-1179/{i}-1"
        area_text = f"{area:.3f}".replace(".", ",")
        rows.append(
            dict(
                order_number="R-26-1179",
                type=glass,
                dimension=f"{w}x{h}",
                quantity=1,
                area=area,
                position=pos,
            )
        )
        for x, label in zip(
            columns[1:], [pos, f"{w} x {h}", area_text, "1", area_text]
        ):
            page.insert_text((x, y), label, fontsize=10)
        page.draw_line((226, y + 5), (547, y + 5), width=0.3)
    for y, name in [(570, "m2"), (594, "Totale")]:
        for x, label in zip(columns[3:], [name, "11", "7,150"]):
            page.insert_text((x, y), label, fontsize=10)
    db.insert_extraction_with_rows(
        source="pdf",
        rows=rows,
        raw_input="data:application/pdf;base64,"
        + base64.b64encode(doc.tobytes()).decode(),
        prepared_text="",
        llm_output_json=json.dumps({}),
        model_used="test",
        hash_value=None,
        client_name="Factory test",
    )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        os.environ.update(
            DB_DIR=directory,
            PLATFORM_ACCESS_CODE=os.environ["PLATFORM_TEST_CODE"],
            PLATFORM_SESSION_SECRET=secrets.token_hex(32),
            FRONTEND_ORIGINS="http://127.0.0.1:5500",
            ORDER_EXTRACTOR_LOAD_DOTENV="false",
            ORDER_EXTRACTOR_MCP_ENABLED="false",
        )
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
        import app

        app.smart_invoice.import_keli(app.db_module, sample_rates())
        seed_reference(app.db_module)
        uvicorn.run(app.app, host="127.0.0.1", port=5055)
