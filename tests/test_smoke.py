from __future__ import annotations

import asyncio
import importlib
import json
import sys
import threading
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient
from tests.platform_access_support import browser_client, telegram_headers


pytestmark = pytest.mark.usefixtures("browser_access")


ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"


def _install_fake_db(monkeypatch) -> Dict[str, List[Dict[str, Any]]]:
    calls: Dict[str, List[Dict[str, Any]]] = {
        "insert_extraction_with_rows": [],
        "update_order_rows": [],
        "update_order_status": [],
        "reopen_order_for_correction": [],
        "create_telegram_file_record": [],
        "create_or_get_telegram_intake": [],
        "update_telegram_file_record": [],
        "touch_telegram_file_record": [],
        "soft_delete_telegram_file_record": [],
        "mark_telegram_file_labels_printed": [],
        "mark_telegram_file_linked_order_opened": [],
        "mark_telegram_file_pdf_printed": [],
        "find_telegram_file_by_sha256": [],
        "find_possible_duplicate_order": [],
    }
    telegram_records: Dict[int, Dict[str, Any]] = {}
    telegram_intake_lock = threading.Lock()

    fake_db = types.ModuleType("db")
    fake_db.init_db = lambda: None
    fake_db.find_similar_corrections = lambda *args, **kwargs: []
    fake_db.bump_correction_hit = lambda *args, **kwargs: None

    def _insert_extraction_with_rows(**kwargs):
        calls["insert_extraction_with_rows"].append(kwargs)
        return {"order_id": 1, "status": "draft"}

    def _update_order_rows(*args, **kwargs):
        calls["update_order_rows"].append({"args": args, "kwargs": kwargs})
        return {}

    def _update_order_status(*args, **kwargs):
        calls["update_order_status"].append({"args": args, "kwargs": kwargs})
        return {"id": args[0] if args else 1, "status": kwargs.get("status")}

    def _reopen_order_for_correction(*args, **kwargs):
        calls["reopen_order_for_correction"].append({"args": args, "kwargs": kwargs})
        return {
            "id": args[0] if args else 1,
            "status": "reviewed",
            "reopen_revision": {"id": 1, "revision_number": 1},
        }

    def _create_telegram_file_record(**kwargs):
        calls["create_telegram_file_record"].append(kwargs)
        record = {
            "id": len(telegram_records) + 1,
            "touched": False,
            "touched_at": None,
            "download_retry_count": 0,
            "retry_count": 0,
            "last_error": None,
            **kwargs,
        }
        telegram_records[record["id"]] = record
        return dict(record)

    def _create_or_get_telegram_intake(**kwargs):
        calls["create_or_get_telegram_intake"].append(kwargs)
        update_id = str(kwargs["telegram_update_id"])
        with telegram_intake_lock:
            for existing in telegram_records.values():
                if existing.get("telegram_update_id") == update_id:
                    return dict(existing), False
            record = {
                "id": len(telegram_records) + 1,
                "touched": False,
                "touched_at": None,
                "stored_filename": "",
                "file_path": "",
                "file_sha256": None,
                "download_retry_count": 0,
                "retry_count": 0,
                "last_error": None,
                "intake_reply_sent_at": None,
                "outcome_reply_sent_at": None,
                **kwargs,
            }
            telegram_records[record["id"]] = record
            return dict(record), True

    def _update_telegram_file_record(*args, **kwargs):
        calls["update_telegram_file_record"].append({"args": args, "kwargs": dict(kwargs)})
        record_id = int(args[0] if args else 1)
        record = telegram_records.setdefault(record_id, {"id": record_id})
        if kwargs.pop("clear_last_error", False):
            record["last_error"] = None
        for key, value in kwargs.items():
            if value is not None:
                record[key] = value
        return dict(record)

    def _touch_telegram_file_record(*args, **kwargs):
        calls["touch_telegram_file_record"].append({"args": args, "kwargs": kwargs})
        return {"id": args[0] if args else 1, "touched": True, "touched_at": "2026-05-02T12:00:00+00:00"}

    def _soft_delete_telegram_file_record(*args, **kwargs):
        calls["soft_delete_telegram_file_record"].append({"args": args, "kwargs": kwargs})
        return {"id": args[0] if args else 1, "deleted": True, "deleted_at": "2026-05-02T12:00:00+00:00"}

    def _mark_telegram_file_labels_printed(*args, **kwargs):
        calls["mark_telegram_file_labels_printed"].append({"args": args, "kwargs": kwargs})
        return {"id": args[0] if args else 1, "linked_order_id": 9, "labels_printed": True, "touched": False}

    def _mark_telegram_file_linked_order_opened(*args, **kwargs):
        calls["mark_telegram_file_linked_order_opened"].append({"args": args, "kwargs": kwargs})
        return {"id": args[0] if args else 1, "linked_order_id": 9, "linked_order_opened": True, "touched": False}

    def _mark_telegram_file_pdf_printed(*args, **kwargs):
        calls["mark_telegram_file_pdf_printed"].append({"args": args, "kwargs": kwargs})
        return {
            "id": args[0] if args else 1,
            "linked_order_id": 9,
            "pdf_printed": True,
            "pdf_printed_at": "2026-05-02T12:00:00+00:00",
            "labels_printed": False,
            "linked_order_opened": False,
            "touched": False,
        }

    fake_db.insert_extraction_with_rows = _insert_extraction_with_rows
    fake_db.update_order_rows = _update_order_rows
    fake_db.create_or_get_telegram_intake = _create_or_get_telegram_intake
    fake_db.create_telegram_file_record = _create_telegram_file_record
    fake_db.update_telegram_file_record = _update_telegram_file_record
    fake_db.touch_telegram_file_record = _touch_telegram_file_record
    fake_db.soft_delete_telegram_file_record = _soft_delete_telegram_file_record
    fake_db.mark_telegram_file_labels_printed = _mark_telegram_file_labels_printed
    fake_db.mark_telegram_file_linked_order_opened = _mark_telegram_file_linked_order_opened
    fake_db.mark_telegram_file_pdf_printed = _mark_telegram_file_pdf_printed
    fake_db.list_telegram_files = lambda *args, **kwargs: []
    fake_db.count_untouched_telegram_files = lambda *args, **kwargs: 0
    fake_db.get_telegram_file_counts = lambda *args, **kwargs: {
        "untouched_count": 0,
        "queued_count": 0,
        "processing_count": 0,
        "failed_count": 0,
    }
    fake_db.find_telegram_file_record = lambda *args, **kwargs: None
    fake_db.find_telegram_file_by_sha256 = lambda *args, **kwargs: None
    fake_db.find_possible_duplicate_order = lambda *args, **kwargs: None
    fake_db.list_unfinished_telegram_file_ids = lambda *args, **kwargs: []
    fake_db.get_telegram_file = lambda file_id: dict(telegram_records[int(file_id)]) if int(file_id) in telegram_records else None
    fake_db.update_order_status = _update_order_status
    fake_db.reopen_order_for_correction = _reopen_order_for_correction
    fake_db.list_order_revisions = lambda *args, **kwargs: []
    fake_db.get_orders = lambda *args, **kwargs: []
    fake_db.get_analysis_orders = lambda *args, **kwargs: []
    fake_db.get_orders_by_identifiers = lambda *args, **kwargs: []
    fake_db.get_order_with_extraction = lambda *args, **kwargs: None
    fake_db.delete_order = lambda *args, **kwargs: False
    fake_db.get_all_rows_for_export = lambda *args, **kwargs: []
    fake_db.save_correction = lambda *args, **kwargs: {}
    fake_db.list_corrections = lambda *args, **kwargs: []
    fake_db.delete_correction = lambda *args, **kwargs: False
    fake_db.normalize_order_status = lambda status, default="draft": (str(status or "").strip().lower() or default)
    fake_db.is_processing_eligible_status = lambda status: str(status or "").strip().lower() in {"approved", "in_production", "completed"}
    fake_db.ORDER_STATUS_SEQUENCE = ("draft", "reviewed", "approved", "in_production", "completed", "archived")
    fake_db.APPROVABLE_STATUSES = {"draft", "reviewed"}
    monkeypatch.setitem(sys.modules, "db", fake_db)
    return calls


def _load_app(monkeypatch, legacy_enabled: str = "false"):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EXTRACTION_MODEL", "gpt-5-mini")
    monkeypatch.setenv("LEGACY_OCR_ENABLED", legacy_enabled)

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    calls = _install_fake_db(monkeypatch)

    for module_name in [
        "app",
        "llm",
        "prompts",
        "schema",
        "validators",
        "dimension_repair",
        "extraction_normalizer",
        "area_dimension_validator",
        "utils_text",
    ]:
        sys.modules.pop(module_name, None)

    app_module = importlib.import_module("app")
    return app_module, calls


def _load_llm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EXTRACTION_MODEL", "gpt-5-mini")
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    _install_fake_db(monkeypatch)
    for module_name in ["llm", "prompts", "utils_text"]:
        sys.modules.pop(module_name, None)
    return importlib.import_module("llm")


def _install_fake_workspace_service(monkeypatch):
    fake_workspace = types.ModuleType("workspace_service")
    fake_workspace.get_workspace_queue = lambda: {
        "groups": {
            "needs_review": [{
                "id": 2,
                "order_id": 2,
                "order_number": "R-26-2002",
                "status": "draft",
                "warnings_count": 1,
                "created_at": "2026-05-10T09:00:00+00:00",
            }],
            "approved_ready": [{
                "id": 1,
                "order_id": 1,
                "order_number": "R-26-1001",
                "status": "approved",
                "warnings_count": 0,
                "approved_at": "2026-05-10T10:00:00+00:00",
            }],
            "processing_done": [],
            "labels_ready": [],
            "finished": [],
        },
        "counts": {
            "needs_review": 1,
            "approved_ready": 1,
            "processing_done": 0,
            "labels_ready": 0,
            "finished": 0,
        },
    }
    fake_workspace.get_recent_production_files = lambda limit=25: {
        "items": [{
            "batch_id": 7,
            "order_id": 1,
            "order_number": "R-26-1001",
            "generated_at": "2026-05-10T11:00:00+00:00",
            "processing_pdf_url": "/api/workspace/files/1/download",
            "labels_pdf_url": "/api/workspace/files/2/download",
        }]
    }
    monkeypatch.setitem(sys.modules, "workspace_service", fake_workspace)


def _bundle(rows: List[Dict[str, Any]], warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    payload = {
        "order_number": rows[0]["order_number"] if rows else "",
        "client_name": "Client A",
        "rows": rows,
        "warnings": warnings or [],
        "confidence": 0.92,
    }
    return {
        "data": payload,
        "raw": payload,
        "raw_response": {"id": "resp_test", "model": "gpt-5-mini"},
        "model_used": "gpt-5-mini",
        "prepared_text": "",
        "declared_units": None,
        "declared_area": None,
        "applied_corrections": [],
        "output_text": "",
    }


def test_ai_decisions_routes_are_retired_even_with_legacy_flag(monkeypatch):
    monkeypatch.setenv("AI_DECISIONS_ENABLED", "true")
    app_module, _ = _load_app(monkeypatch)
    client = browser_client(app_module.app)

    features = client.get("/api/features")
    assert features.status_code == 200
    assert "ai_decisions" not in features.json()
    assert client.get("/api/ai-decisions").status_code == 404
    assert client.post("/api/ai-decisions/orders/1/evaluate").status_code == 404
    assert client.post("/api/ai-decisions/1/override", json={"action": "review"}).status_code == 404


def test_text_pdf_extracts_rows(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-1001",
                "type": "2 VETRI 33.1F + 14 + 33.1 LOWE C.CALDO 28mm",
                "dimension": "520x1168",
                "position": "1-1",
                "quantity": 1,
                "area": 0.607,
            }
        ]
    )
    app_module._store_telegram_pdf = lambda raw_bytes, original_filename: {
        "original_filename": original_filename,
        "stored_filename": "stored.pdf",
        "file_path": "/tmp/stored.pdf",
        "file_size": len(raw_bytes),
    }
    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("text-order.pdf", b"%PDF-1.7\ntext-pdf", "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["order_number"] == "R-26-1001"
    assert len(data["rows"]) == 1
    assert data["rows"][0]["dimension"] == "520x1168"
    assert data["extraction_method"] == "base64_pdf_visual"
    assert data["model_used"] == "gpt-5-mini"

    stored = calls["insert_extraction_with_rows"][0]
    assert stored["raw_input"].startswith("data:application/pdf;base64,")
    assert stored["model_used"] == "gpt-5-mini"
    assert stored["client_name"] == "Client A"


def test_keli_pdf_uses_correlated_document_as_order_number(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    source_text = (
        "*** KELI ALBANIA ***\n"
        "ORDINE DI VETRO 26-0075\n"
        "DOCUMENTO CORRELATO R - 26-0488\n"
    )
    app_module.extract_pdf_text_layer_text = lambda _pdf_bytes: source_text
    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "26-0075",
                "type": "2 VETRI 33.1F + 14 + 33.1 LOWE C.CALDO 28mm",
                "dimension": "520x1168",
                "position": "R-26-0488/1-1",
                "quantity": 1,
                "area": 0.607,
            }
        ]
    )

    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("keli-order.pdf", b"%PDF-1.7\nkeli", "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["order_number"] == "R-26-0488"
    assert data["supplier_document_number"] == "26-0075"
    assert data["rows"][0]["order_number"] == "R-26-0488"
    assert data["rows"][0]["position"] == "R-26-0488/1-1"

    stored = calls["insert_extraction_with_rows"][0]
    assert stored["rows"][0]["order_number"] == "R-26-0488"
    assert stored["rows"][0]["position"] == "R-26-0488/1-1"
    assert stored["source_metadata"]["supplier_document_number"] == "26-0075"
    assert stored["prepared_text"] == source_text
    stored_llm_output = json.loads(stored["llm_output_json"])
    assert stored_llm_output["order_number"] == "26-0075"
    assert stored_llm_output["_meta"]["parsed_result"]["order_number"] == "26-0075"
    assert stored_llm_output["_meta"]["normalized_result"]["order_number"] == "R-26-0488"


def test_invoice_ai_glass_match_route_keeps_api_key_on_backend(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    sentinel_client = object()
    captured = {}
    app_module.get_client = lambda: sentinel_client

    def _match(client, *, raw_name, known_types):
        captured.update(
            client=client,
            raw_name=raw_name,
            known_types=known_types,
        )
        return "33.1Satinato"

    app_module.match_invoice_glass_type = _match
    client = browser_client(app_module.app)

    response = client.post(
        "/api/invoices/ai/glass-match",
        json={
            "raw_name": "33.1 STAINATO",
            "known_types": ["4F", "33.1Satinato"],
        },
    )

    assert response.status_code == 200
    assert response.json() == {"match": "33.1Satinato"}
    assert captured == {
        "client": sentinel_client,
        "raw_name": "33.1 STAINATO",
        "known_types": ["4F", "33.1Satinato"],
    }


def test_production_sheet_routes_are_presentation_only_and_use_server_client(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setattr(app_module, "APP_KEY", None)
    source = {"text":"Mother Sheet – Orders: R-26-0883\n4F\n[Order R-26-0883]\n1 – 400 × 1200 × 2",
              "glass_headers":["4F"], "order_headers":["[Order R-26-0883]"], "row_count":1,"piece_count":2}
    client = browser_client(app_module.app)
    result = client.post("/api/production-sheets/preview", json={"source":source})
    assert result.status_code == 200 and result.json()["copies"] == 2
    assert result.json()["sheet_count"] == 1
    sentinel = object()
    captured = []
    app_module.get_client = lambda: sentinel
    app_module.similar_sheets = lambda *_: []
    app_module.suggest_sheet = lambda ai_client,payload,memory: (captured.append(ai_client) or {"proposal":{},"preview":{}})
    response = client.post("/api/production-sheets/ai",json={"source":source,"instruction":"Choose layout","images":["fixture"],
        "rendered":{"layout":"cuttable","columns":1,"orientation":"landscape","pages_per_copy":1,"sheet_count":1,"sampled_pages":[1]}})
    assert response.status_code == 200 and captured == [sentinel]
    assert not calls["update_order_rows"] and not calls["update_order_status"] and not calls["insert_extraction_with_rows"]
    assert client.post("/api/production-sheets/preview",json={"source":source,"api_key":"not-accepted"}).status_code == 422


def test_production_sheet_routes_honor_app_access_and_keep_ai_failures_recoverable(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.APP_KEY = "test-app-key"
    source = {"text":"Mother Sheet\n4F\n1 – 400 × 1200 × 2", "glass_headers":["4F"], "row_count":1,"piece_count":2}
    client = TestClient(app_module.app)
    assert client.post("/api/production-sheets/preview", json={"source":source}).status_code == 401
    response = client.post("/api/production-sheets/preview",json={"source":source},headers={"X-App-Key":"test-app-key"})
    assert response.status_code == 200
    app_module.APP_KEY = None
    client = browser_client(app_module.app)
    app_module.suggest_sheet = lambda *_args: (_ for _ in ()).throw(TimeoutError())
    response = client.post("/api/production-sheets/ai",json={"source":source,"instruction":"Choose layout","images":["fixture"],
        "rendered":{"layout":"cuttable","columns":1,"orientation":"landscape","pages_per_copy":1,"sheet_count":1,"sampled_pages":[1]}})
    assert response.status_code == 502 and "current sheet" in response.json()["detail"]


def test_production_sheet_ai_timeout_is_specific_and_does_not_expose_upstream_details(monkeypatch,caplog):
    import httpx
    import openai
    app_module,calls = _load_app(monkeypatch,legacy_enabled="false")
    request = httpx.Request("POST","https://api.openai.com/v1/responses")
    error = openai.APITimeoutError(request=request)
    error.__cause__ = httpx.ReadTimeout("private upstream details",request=request)
    app_module.suggest_sheet = lambda *_args: (_ for _ in ()).throw(error)
    app_module.similar_sheets = lambda *_: []
    source = {"text":"Mother Sheet\n4F\n1 – 400 × 1200 × 2", "glass_headers":["4F"],"row_count":1,"piece_count":2}
    response = browser_client(app_module.app).post("/api/production-sheets/ai",json={"source":source,"instruction":"Larger text","images":["fixture"],
        "rendered":{"layout":"cuttable","columns":1,"orientation":"landscape","pages_per_copy":1,"sheet_count":1,"sampled_pages":[1]}})
    assert response.status_code == 504
    assert "too long" in response.json()["detail"] and "current sheet" in response.json()["detail"]
    assert "phase=ReadTimeout" in caplog.text
    assert "private upstream details" not in response.text + caplog.text
    assert not calls["update_order_rows"] and not calls["update_order_status"] and not calls["insert_extraction_with_rows"]


def test_invoice_ai_line_analysis_route_returns_validated_result(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    expected = {
        "normalizedType": "2 vetri 4F + 16 + 4 LowE",
        "glassKey": "4 LowE",
        "spacerMode": "normal",
        "isLaminated": False,
        "confidence": 0.88,
        "reason": "Normalized OCR spelling.",
    }
    app_module.get_client = lambda: object()
    app_module.analyze_invoice_line = lambda client, **kwargs: expected
    client = browser_client(app_module.app)

    response = client.post(
        "/api/invoices/ai/analyze-line",
        json={
            "raw_line": "2 vetri 4F + 16 + 4 LOE",
            "known_glass_types": ["4F", "4 LowE"],
        },
    )

    assert response.status_code == 200
    assert response.json() == {"analysis": expected}


def test_price_config_preserves_factory_component_aliases(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")

    config = app_module._coerce_price_config({
        "componentAliases": {
            "Termik": "4 LowE",
            "Tr": "4F",
        },
    })

    assert config["componentAliases"]["termik"] == "4lowe"
    assert config["componentAliases"]["tr"] == "4f"


def test_analysis_summary_route_returns_server_computed_snapshot(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    captured = {}

    def _analysis_orders(statuses):
        captured["statuses"] = tuple(statuses)
        return [
            {
                "id": 7,
                "created_at": "2026-06-10T08:00:00Z",
                "client": "Client A",
                "order_numbers": ["R-7"],
                "rows": [
                    {
                        "type": "LowE",
                        "dimension": "1000x1000",
                        "quantity": 2,
                        "area": 2.0,
                    }
                ],
            }
        ]

    app_module.get_analysis_orders = _analysis_orders
    client = browser_client(app_module.app)
    response = client.get(
        "/analysis/summary",
        params={
            "start_date": "2026-06-10",
            "end_date": "2026-06-10",
            "compare_previous": "false",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["kpis"]["orders"] == 1
    assert payload["kpis"]["units"] == 2
    assert payload["topClients"][0]["client"] == "Client A"
    assert captured["statuses"] == ("approved", "in_production", "completed")


def test_pdf_visual_llm_uses_input_file_payload(monkeypatch):
    llm_module = _load_llm(monkeypatch)
    captured: Dict[str, Any] = {}

    class _Response:
        status_code = 200

        def json(self):
            return {
                "id": "resp_1",
                "model": "gpt-5-mini",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": (
                                    '{"order_number":"R-26-9901","client_name":"A",'
                                    '"rows":[{"order_number":"R-26-9901","type":"X","dimension":"500x500",'
                                    '"position":"1-1","quantity":1,"area":0.25}],"warnings":[],"confidence":0.9}'
                                ),
                            }
                        ],
                    }
                ],
            }

    def _fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return _Response()

    llm_module.httpx.post = _fake_post
    bundle = llm_module.call_llm_for_pdf_base64_visual(b"%PDF-1.7\nabc", filename="sample.pdf")

    user_content = captured["json"]["input"][1]["content"]
    file_item = [item for item in user_content if item.get("type") == "input_file"][0]
    assert captured["url"].endswith("/v1/responses")
    assert file_item["filename"] == "sample.pdf"
    assert file_item["file_data"].startswith("data:application/pdf;base64,")
    assert bundle["data"]["order_number"] == "R-26-9901"


def test_sol_extraction_default_preserves_request_contracts_and_model_override(monkeypatch):
    llm_module = _load_llm(monkeypatch)
    monkeypatch.delenv("EXTRACTION_MODEL")
    llm_module = importlib.reload(llm_module)
    assert llm_module.EXTRACTION_MODEL == "gpt-6-sol"
    payload = {"order_number": "R-26-9901", "client_name": "A", "rows": [
        {"order_number": "R-26-9901", "type": "LOWE", "dimension": "632x1157", "position": "1-1", "quantity": 1, "area": 0.731}
    ], "warnings": [], "confidence": 0.9}
    captured = []

    def fake_post(url, headers, json, timeout):
        captured.append(json)
        return types.SimpleNamespace(status_code=200, json=lambda: {
            "model": json["model"], "output_text": __import__("json").dumps(payload),
        })

    def fake_completion(**kwargs):
        captured.append(kwargs)
        return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=json.dumps(payload)),
        )])

    monkeypatch.setattr(llm_module.httpx, "post", fake_post)
    monkeypatch.setattr(llm_module, "get_client", lambda: types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=fake_completion)),
    ))
    for model in ("gpt-6-sol", "gpt-5.6-terra", "gpt-5.4-nano"):
        if model != "gpt-6-sol":
            monkeypatch.setenv("EXTRACTION_MODEL", model)
        captured.clear()
        pdf = llm_module.call_llm_for_pdf_base64_visual(b"%PDF-1.7\nfixture", "fixture.pdf")
        image = llm_module.call_llm_for_image_visual(b"image-fixture", "fixture.png", "image/png")
        text = llm_module.call_llm_for_extraction("R-26-9901 1-1 LOWE 632x1157 1 0.731")
        pages = llm_module.call_llm_for_extraction_multi(["R-26-9901 1-1 LOWE 632x1157 1 0.731"])
        assert len(captured) == 4
        assert all(bundle["model_used"] == model for bundle in (pdf, image, text, pages))
        for index, request in enumerate(captured):
            assert request["model"] == model
            if index < 2:
                assert request["text"]["format"]["strict"] is True
                expected_effort = "medium" if model == "gpt-6-sol" else "none" if model == "gpt-5.6-terra" else None
                assert request.get("reasoning") == ({"effort": expected_effort} if expected_effort else None)
            else:
                assert request["response_format"]["json_schema"]["strict"] is True
                expected_effort = "medium" if model == "gpt-6-sol" else "none" if model == "gpt-5.6-terra" else None
                assert request.get("reasoning_effort") == expected_effort
                if model == "gpt-6-sol":
                    assert "temperature" not in request
                else:
                    assert request["temperature"] == 0.0


def test_scanned_pdf_extracts_rows(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-1002",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "704x2301",
                "position": "12-3",
                "quantity": 2,
                "area": 3.24,
            }
        ],
        warnings=["visual_parse_note: scanned image style PDF"],
    )
    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("scan-order.pdf", b"%PDF-1.7\nscan-pdf", "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data["rows"]) == 1
    assert any("scanned image style PDF" in w for w in data["warnings"])


def test_invalid_rows_are_flagged(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "",
                "type": "",
                "dimension": "",
                "position": "",
                "quantity": 1,
                "area": 0.0,
            }
        ]
    )
    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("invalid-order.pdf", b"%PDF-1.7\ninvalid", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    flattened = [msg for row in body["row_warnings"].values() for msg in row]
    assert any("missing_required_field:dimension" in msg for msg in flattened)
    assert any("missing_required_field:position" in msg for msg in flattened)
    assert any("missing_required_field:type" in msg for msg in flattened)


def test_pdf_missing_dimension_is_recovered_before_saving_draft_and_keeps_raw_reading(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-1004",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "",
                "position": "3-1",
                "quantity": 1,
                "area": 0.72,
            },
            {
                "order_number": "R-26-1004",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "500x1000",
                "position": "4-1",
                "quantity": 1,
                "area": 0.5,
            },
        ]
    )
    repair_calls: List[Dict[str, Any]] = []

    def _fake_ocr_fallback(**kwargs):
        repair_calls.append(kwargs)
        return {
            "success": True,
            "target_field": kwargs["target_field"],
            "original_value": "",
            "suggested_value": "600x1200",
            "confidence": 0.91,
            "method": "openai_vision_page_ocr",
            "reason": "test repair",
            "evidence": {"ocr_text": "600x1200", "page": 1},
            "safe_to_auto_apply": False,
        }

    app_module.ocr_fallback_row_repair = _fake_ocr_fallback
    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("missing-dimension.pdf", b"%PDF-1.7\nmissing-dimension", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(repair_calls) == 1
    assert repair_calls[0]["row_index"] == 0
    assert repair_calls[0]["target_field"] == "dimension"
    assert body["rows"][0]["dimension"] == "600x1200"
    assert body["rows"][0]["dimension_prefilled"] is True
    assert body["rows"][0]["dimension_repaired"] == "600x1200"
    assert body["rows"][0]["raw_base64_value"]["dimension"] == ""
    assert body["rows"][0]["raw_ocr_value"]["dimension"] == "600x1200"
    assert "dimension_repaired" not in body["rows"][1]

    stored_rows = calls["insert_extraction_with_rows"][0]["rows"]
    assert stored_rows[0]["dimension"] == "600x1200"
    assert stored_rows[0]["raw_base64_value"]["dimension"] == ""
    stored_meta = json.loads(calls["insert_extraction_with_rows"][0]["llm_output_json"])
    assert stored_meta["rows"][0]["dimension"] == ""
    assert stored_meta["_meta"]["ocr_row_overlays"][0]["dimension_prefilled"] is True
    assert not any("missing_required_field:dimension" in warning for warning in body["row_warnings"].get("0", []))
    assert "RECOVERED_DIMENSION_REVIEW" in [issue["code"] for issue in body["rows"][0]["diagnostics"]["issues"]]
    assert stored_rows[1]["dimension"] == "500x1000"
    assert "dimension_repaired" not in stored_rows[1]

    extraction = {"llm_output_json": calls["insert_extraction_with_rows"][0]["llm_output_json"]}
    canonical = [{key: stored_rows[0][key] for key in ("order_number", "type", "dimension", "position", "quantity", "area")}]
    reviewed = app_module._with_stored_ocr_overlays(canonical, extraction, editable=True)
    assert reviewed[0]["dimension"] == "600x1200"
    assert reviewed[0]["dimension_prefilled"] is True
    assert "dimension_prefilled" not in canonical[0]
    approved = app_module._with_stored_ocr_overlays(canonical, extraction, editable=False)
    assert "dimension_prefilled" not in approved[0]
    manually_corrected = [{**canonical[0], "dimension": "700x900"}]
    corrected = app_module._with_stored_ocr_overlays(manually_corrected, extraction, editable=True)
    assert corrected[0]["dimension"] == "700x900"
    assert "dimension_prefilled" not in corrected[0]


def test_automatic_dimension_recovery_does_not_fill_uncertain_or_malformed_results(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")
    row = {"order_number": "R-26-0781", "type": "LOWE", "position": "1-1", "dimension": "", "quantity": 1, "area": 0.73}
    for value, confidence in [("632x1157", 0.79), ("632x1157", 1.1), ("632x0000", 0.9), ("632x1157 or 637x1098", 0.9)]:
        app_module.ocr_fallback_row_repair = lambda **kwargs: {
            "success": True, "suggested_value": value, "confidence": confidence,
            "method": "openai_vision_page_ocr",
        }
        result = app_module._run_targeted_ocr_repair_for_missing_fields([row], [row], pdf_bytes=b"pdf", pdf_id="test")
        assert result["rows"][0]["dimension"] == ""
        assert result["rows"][0]["needs_manual_review"] is True
        assert result["repair_attempts"][0]["success"] is False
        assert row["dimension"] == ""


def test_extraction_removes_dimension_from_type_once(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")

    bad_type = "2 VETRI 33.1 SATINAT +14+33.1 LOWE 522 x 1262 C.CALDO 28mm"
    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-0379",
                "type": bad_type,
                "dimension": "522x1262",
                "position": "97-1",
                "quantity": 1,
                "area": 0.66,
            },
            {
                "order_number": "R-26-0379",
                "type": bad_type,
                "dimension": "522x1262",
                "position": "98-1",
                "quantity": 1,
                "area": 0.66,
            },
        ],
        warnings=["duplicate warning", "duplicate warning"],
    )
    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("dimension-type.pdf", b"%PDF-1.7\ndimension-type", "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    expected_type = "2 VETRI 33.1 SATINAT +14+33.1 LOWE C.CALDO 28mm"
    assert [row["type"] for row in data["rows"]] == [expected_type, expected_type]
    assert data["warnings"].count("Dimension-like text was removed from type field") == 1
    assert data["warnings"].count("duplicate warning") == 1
    stored_rows = calls["insert_extraction_with_rows"][0]["rows"]
    assert [row["type"] for row in stored_rows] == [expected_type, expected_type]


def test_approved_orders_not_overwritten(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")

    app_module.insert_extraction_with_rows = lambda **kwargs: {"order_id": 77, "status": "approved"}
    app_module.update_order_rows = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("update_order_rows must not be called during extraction")
    )
    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-1003",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "600x1200",
                "position": "2-1",
                "quantity": 1,
                "area": 0.72,
            }
        ]
    )

    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("approved-check.pdf", b"%PDF-1.7\napproved", "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "approved"
    assert data["saved_order_id"] == 77
    assert calls["update_order_rows"] == []


def test_telegram_pdf_document_extracts_as_draft_with_metadata(monkeypatch, tmp_path):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    replies: List[Dict[str, Any]] = []
    enqueued: List[int] = []

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-2001",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "600x1200",
                "position": "1-1",
                "quantity": 1,
                "area": 0.72,
            }
        ]
    )

    async def _download(token, file_id):
        return b"%PDF-1.7\ntelegram", {"file_path": "documents/order.pdf"}

    async def _reply(token, chat_id, message_id, text):
        replies.append({"chat_id": chat_id, "message_id": message_id, "text": text})

    app_module._telegram_download_file = _download
    app_module._telegram_reply = _reply
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True
    stored_path = tmp_path / "order.pdf"

    def _store(raw_bytes, original_filename):
        stored_path.write_bytes(raw_bytes)
        return {
            "original_filename": original_filename,
            "stored_filename": stored_path.name,
            "file_path": str(stored_path),
            "file_size": len(raw_bytes),
        }

    app_module._store_telegram_file = _store
    app_module._safe_telegram_file_path = lambda record: Path(record["file_path"])

    client = browser_client(app_module.app)
    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "update_id": 1,
            "message": {
                "message_id": 42,
                "chat": {"id": -100123, "type": "group"},
                "from": {"first_name": "Ada", "last_name": "Lovelace"},
                "caption": "Please process",
                "document": {
                    "file_id": "file_pdf",
                    "file_name": "order.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 1024,
                },
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert replies == []
    assert calls["insert_extraction_with_rows"] == []
    assert enqueued == [1]
    intake = calls["create_or_get_telegram_intake"][0]
    assert intake["original_filename"] == "order.pdf"
    assert intake["extraction_status"] == "download_queued"
    assert intake["telegram_file_id"] == "file_pdf"
    assert intake["telegram_caption"] == "Please process"

    asyncio.run(app_module._process_telegram_queue_job(1))

    stored = calls["insert_extraction_with_rows"][0]
    assert stored["source"] == "telegram"
    assert stored["source_metadata"]["telegram_chat_id"] == -100123
    assert stored["source_metadata"]["telegram_message_id"] == 42
    assert stored["source_metadata"]["telegram_sender_name"] == "Ada Lovelace"
    assert stored["source_metadata"]["original_filename"] == "order.pdf"
    assert stored["source_metadata"]["caption"] == "Please process"
    assert stored["raw_input"].startswith("data:application/pdf;base64,")
    assert calls["update_order_rows"] == []
    assert any(
        call["kwargs"].get("extraction_status") == "processing"
        for call in calls["update_telegram_file_record"]
    )
    extracted_updates = [
        call["kwargs"]
        for call in calls["update_telegram_file_record"]
        if call["kwargs"].get("extraction_status") == "extracted"
    ]
    assert extracted_updates[-1]["linked_order_id"] == 1
    assert [reply["text"] for reply in replies] == [
        "Order received ✅ Queued for extraction.",
        "Extraction finished ✅ Please review in platform.",
    ]


def test_telegram_photo_uses_largest_image(monkeypatch, tmp_path):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    seen: Dict[str, Any] = {}
    enqueued: List[int] = []

    app_module.call_llm_for_image_visual = lambda image_bytes, filename, mime_type: _bundle(
        [
            {
                "order_number": "R-26-2002",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "500x1000",
                "position": "2-1",
                "quantity": 2,
                "area": 1.0,
            }
        ]
    )

    async def _download(token, file_id):
        seen["file_id"] = file_id
        return b"\xff\xd8image", {"file_path": "photos/order.jpg"}

    async def _reply(*args, **kwargs):
        return None

    app_module._telegram_download_file = _download
    app_module._telegram_reply = _reply
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True
    stored_path = tmp_path / "photo.jpg"

    def _store(raw_bytes, original_filename):
        stored_path.write_bytes(raw_bytes)
        return {
            "original_filename": original_filename,
            "stored_filename": stored_path.name,
            "file_path": str(stored_path),
            "file_size": len(raw_bytes),
        }

    app_module._store_telegram_file = _store
    app_module._safe_telegram_file_path = lambda record: Path(record["file_path"])

    client = browser_client(app_module.app)
    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 43,
                "chat": {"id": 321, "type": "private"},
                "photo": [
                    {"file_id": "small", "file_unique_id": "s", "width": 100, "height": 100, "file_size": 1000},
                    {"file_id": "large", "file_unique_id": "l", "width": 1000, "height": 1000, "file_size": 3000},
                ],
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert seen == {}
    assert enqueued == [1]
    assert calls["create_or_get_telegram_intake"][0]["mime_type"] == "image/jpeg"
    assert calls["create_or_get_telegram_intake"][0]["telegram_file_id"] == "large"

    asyncio.run(app_module._process_telegram_queue_job(1))

    assert seen["file_id"] == "large"
    stored = calls["insert_extraction_with_rows"][0]
    assert stored["source"] == "telegram"
    assert stored["raw_input"].startswith("data:image/jpeg;base64,")


def test_telegram_text_message_is_ignored(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    client = browser_client(app_module.app)

    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={"message": {"message_id": 44, "chat": {"id": 1}, "text": "hello"}},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ignored"
    assert calls["insert_extraction_with_rows"] == []


def test_telegram_missing_token_is_durably_accepted_for_background_failure(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    enqueued: List[int] = []
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True
    client = browser_client(app_module.app)

    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 45,
                "chat": {"id": 1},
                "document": {
                    "file_id": "file_pdf",
                    "file_name": "order.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 1024,
                },
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert enqueued == [1]
    assert calls["create_or_get_telegram_intake"][0]["extraction_status"] == "download_queued"


def test_telegram_webhook_secret_is_validated(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "expected-secret")
    client = browser_client(app_module.app)

    response = client.post(
        "/webhook/telegram",
        headers={"X-Telegram-Bot-Api-Secret-Token": "wrong-secret"},
        json={
            "message": {
                "message_id": 45,
                "chat": {"id": 1},
                "document": {
                    "file_id": "file_pdf",
                    "file_name": "order.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 1024,
                },
            }
        },
    )

    assert response.status_code == 401
    assert calls["insert_extraction_with_rows"] == []


def test_awa_summary_timeline_and_suggestions_load(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    _install_fake_workspace_service(monkeypatch)
    client = browser_client(app_module.app)

    summary = client.get("/api/awa/summary")
    timeline = client.get("/api/awa/timeline")
    suggestions = client.get("/api/awa/suggestions")

    assert summary.status_code == 200
    assert summary.json()["ready_to_process"] == 1
    assert summary.json()["needs_review"] == 1
    assert timeline.status_code == 200
    assert timeline.json()["items"]
    assert suggestions.status_code == 200
    assert any(item["type"] == "process_approved_order" for item in suggestions.json()["items"])


def test_awa_explain_reject_and_approve_are_supervised(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    _install_fake_workspace_service(monkeypatch)
    client = browser_client(app_module.app)
    action_id = client.get("/api/awa/suggestions").json()["items"][0]["id"]

    explain = client.post("/api/awa/explain", json={"action_id": action_id})
    rejected = client.post("/api/awa/reject-action", json={"action_id": action_id})
    approved = client.post("/api/awa/approve-action", json={"action_id": action_id})

    assert explain.status_code == 200
    assert "will not mutate raw data" in explain.json()["message"]
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert approved.status_code == 200
    assert approved.json()["message"] == "AWA action approval is not connected yet."


def test_telegram_pdf_extraction_failure_still_stores_file(monkeypatch, tmp_path):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    replies: List[str] = []
    enqueued: List[int] = []
    app_module.TELEGRAM_EXTRACTION_MAX_RETRIES = 0

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: (_ for _ in ()).throw(RuntimeError("boom"))

    async def _download(token, file_id):
        return b"%PDF-1.7\ntelegram", {"file_path": "documents/order.pdf"}

    async def _reply(token, chat_id, message_id, text):
        replies.append(text)

    app_module._telegram_download_file = _download
    app_module._telegram_reply = _reply
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True
    stored_path = tmp_path / "failed.pdf"

    def _store(raw_bytes, original_filename):
        stored_path.write_bytes(raw_bytes)
        return {
            "original_filename": original_filename,
            "stored_filename": stored_path.name,
            "file_path": str(stored_path),
            "file_size": len(raw_bytes),
        }

    app_module._store_telegram_file = _store
    app_module._safe_telegram_file_path = lambda record: Path(record["file_path"])

    client = browser_client(app_module.app)
    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 48,
                "chat": {"id": 1},
                "document": {
                    "file_id": "file_pdf",
                    "file_name": "failed.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 1024,
                },
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert enqueued == [1]
    assert calls["create_or_get_telegram_intake"][0]["original_filename"] == "failed.pdf"
    assert calls["insert_extraction_with_rows"] == []
    assert replies == []

    asyncio.run(app_module._process_telegram_queue_job(1))

    assert calls["insert_extraction_with_rows"] == []
    failed_updates = [
        call["kwargs"]
        for call in calls["update_telegram_file_record"]
        if call["kwargs"].get("extraction_status") == "failed"
    ]
    assert failed_updates[-1]["last_error"]
    assert replies == [
        "Order received ✅ Queued for extraction.",
        "Extraction failed ⚠️ Original PDF is saved in Telegram Files.",
    ]


def test_telegram_file_size_limit(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    replies: List[str] = []

    async def _reply(token, chat_id, message_id, text):
        replies.append(text)

    app_module._telegram_reply = _reply
    client = browser_client(app_module.app)

    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 46,
                "chat": {"id": 1},
                "document": {
                    "file_id": "large_pdf",
                    "file_name": "large.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 5 * 1024 * 1024 + 1,
                },
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "too_large"
    assert replies == ["File is too large. Max size is 5MB."]
    assert calls["insert_extraction_with_rows"] == []


def test_telegram_unsupported_document_replies_cleanly(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    replies: List[str] = []

    async def _reply(token, chat_id, message_id, text):
        replies.append(text)

    app_module._telegram_reply = _reply
    client = browser_client(app_module.app)
    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 47,
                "chat": {"id": 1},
                "document": {
                    "file_id": "txt",
                    "file_name": "notes.txt",
                    "mime_type": "text/plain",
                    "file_size": 100,
                },
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "unsupported"
    assert replies == ["Only PDF/image orders are supported."]
    assert calls["insert_extraction_with_rows"] == []
    assert calls["create_telegram_file_record"] == []


def test_telegram_file_view_download_and_path_traversal(monkeypatch, tmp_path):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.DATA_DIR = tmp_path
    stored = app_module._store_telegram_pdf(b"%PDF-1.7\nsaved", "customer/../order.pdf")

    app_module.get_telegram_file = lambda file_id: {
        "id": file_id,
        "original_filename": "order.pdf",
        "stored_filename": stored["stored_filename"],
        "file_path": stored["file_path"],
        "mime_type": "application/pdf",
    }
    client = browser_client(app_module.app)

    view = client.get("/telegram-files/1/view")
    download = client.get("/telegram-files/1/download")
    assert view.status_code == 200
    assert view.headers["content-type"].startswith("application/pdf")
    assert b"%PDF-1.7" in view.content
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]

    outside = tmp_path.parent / "outside.pdf"
    outside.write_bytes(b"%PDF-1.7\noutside")
    app_module.get_telegram_file = lambda file_id: {
        "id": file_id,
        "original_filename": "outside.pdf",
        "stored_filename": "outside.pdf",
        "file_path": str(outside),
        "mime_type": "application/pdf",
    }
    blocked = client.get("/telegram-files/2/view")
    assert blocked.status_code == 404


def test_telegram_files_list_and_touch_status(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    list_calls = []
    item = {
        "id": 7,
        "original_filename": "order.pdf",
        "mime_type": "application/pdf",
        "file_size": 100,
        "extraction_status": "extracted",
        "touched": False,
        "touched_at": None,
        "view_url": "/telegram-files/7/view",
        "download_url": "/telegram-files/7/download",
    }

    def _list_telegram_files(*args, **kwargs):
        list_calls.append({"args": args, "kwargs": kwargs})
        return [item]

    app_module.list_telegram_files = _list_telegram_files
    app_module.count_untouched_telegram_files = lambda: 1
    app_module.get_telegram_file_counts = lambda: {
        "untouched_count": 1,
        "queued_count": 0,
        "processing_count": 0,
        "failed_count": 0,
    }
    client = browser_client(app_module.app)

    listed = client.get("/telegram-files")
    assert listed.status_code == 200
    assert listed.json()["items"][0]["touched"] is False
    assert listed.json()["untouched_count"] == 1
    assert list_calls[-1]["kwargs"]["touched"] is False

    listed_all = client.get("/telegram-files?touched=all")
    assert listed_all.status_code == 200
    assert list_calls[-1]["kwargs"]["touched"] is None

    listed_touched = client.get("/telegram-files?touched=true")
    assert listed_touched.status_code == 200
    assert list_calls[-1]["kwargs"]["touched"] is True

    app_module.count_untouched_telegram_files = lambda: 0
    app_module.get_telegram_file_counts = lambda: {
        "untouched_count": 0,
        "queued_count": 0,
        "processing_count": 0,
        "failed_count": 0,
    }
    touched = client.post("/telegram-files/7/touch")
    assert touched.status_code == 200
    assert touched.json()["file"]["touched"] is True
    assert touched.json()["untouched_count"] == 0
    assert calls["touch_telegram_file_record"][0]["args"] == (7,)


def test_telegram_handling_step_endpoints_return_updated_file(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.get_telegram_file = lambda file_id: {
        "id": file_id,
        "linked_order_id": 9,
        "extraction_status": "extracted",
        "touched": False,
    }
    client = browser_client(app_module.app)

    labels = client.post("/telegram-files/7/mark-labels-printed")
    assert labels.status_code == 200
    assert labels.json()["file"]["labels_printed"] is True
    assert calls["mark_telegram_file_labels_printed"][0]["args"] == (7,)

    opened = client.post("/telegram-files/7/mark-linked-order-opened")
    assert opened.status_code == 200
    assert opened.json()["file"]["linked_order_opened"] is True
    assert calls["mark_telegram_file_linked_order_opened"][0]["args"] == (7,)


def test_telegram_pdf_printed_endpoint_returns_updated_file(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    client = browser_client(app_module.app)

    response = client.post("/telegram-files/7/mark-pdf-printed")

    assert response.status_code == 200
    file = response.json()["file"]
    assert file["pdf_printed"] is True
    assert file["pdf_printed_at"]
    assert file["labels_printed"] is False
    assert file["linked_order_opened"] is False
    assert file["touched"] is False
    assert calls["mark_telegram_file_pdf_printed"][0]["args"] == (7,)


def test_telegram_handling_step_endpoint_rejects_unlinked_file(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.get_telegram_file = lambda file_id: {
        "id": file_id,
        "linked_order_id": None,
        "extraction_status": "received",
        "touched": False,
    }
    client = browser_client(app_module.app)

    response = client.post("/telegram-files/7/mark-labels-printed")
    assert response.status_code == 409
    assert calls["mark_telegram_file_labels_printed"] == []


def test_telegram_file_delete_endpoint_soft_deletes_and_archives_linked_draft(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.get_telegram_file = lambda file_id: {
        "id": file_id,
        "linked_order_id": 9,
        "linked_order": {"id": 9, "status": "draft"},
        "extraction_status": "extracted",
        "touched": False,
    }
    client = browser_client(app_module.app)

    response = client.delete("/telegram-files/7?also_delete_linked_order=true")
    assert response.status_code == 200
    data = response.json()
    assert data["file"]["deleted"] is True
    assert data["linked_order_deleted"] is True
    assert calls["soft_delete_telegram_file_record"][0]["args"] == (7,)
    assert calls["update_order_status"][0]["args"] == (9,)
    assert calls["update_order_status"][0]["kwargs"]["status"] == "archived"


def test_telegram_file_delete_endpoint_preserves_approved_linked_order(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.get_telegram_file = lambda file_id: {
        "id": file_id,
        "linked_order_id": 9,
        "linked_order": {"id": 9, "status": "approved"},
        "extraction_status": "extracted",
        "touched": False,
    }
    client = browser_client(app_module.app)

    response = client.delete("/telegram-files/7?also_delete_linked_order=true")
    assert response.status_code == 200
    data = response.json()
    assert data["file"]["deleted"] is True
    assert data["linked_order_deleted"] is False
    assert data["warning"] == "Linked order is not draft and was not deleted."
    assert calls["update_order_status"] == []


def test_telegram_sse_broadcast_payload_is_public(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    public = app_module._public_telegram_file(
        {
            "id": 1,
            "original_filename": "order.pdf",
            "file_path": "/data/telegram-files/private.pdf",
            "stored_filename": "private.pdf",
            "telegram_file_id": "secret-ish-file-id",
            "view_url": "/telegram-files/1/view",
        }
    )
    assert public["id"] == 1
    assert public["view_url"] == "/telegram-files/1/view"
    assert "file_path" not in public
    assert "stored_filename" not in public
    assert "telegram_file_id" not in public

    async def _run():
        queue = asyncio.Queue()
        with app_module._telegram_event_clients_lock:
            app_module._telegram_event_clients.add(queue)
        app_module._telegram_event_loop = asyncio.get_running_loop()
        try:
            app_module.broadcastTelegramFileEvent("telegram_counts_updated", {"counts": {"untouched_count": 2}})
            message = await asyncio.wait_for(queue.get(), timeout=1)
        finally:
            with app_module._telegram_event_clients_lock:
                app_module._telegram_event_clients.discard(queue)
        return message

    delivered = asyncio.run(_run())
    assert delivered == {"type": "telegram_counts_updated", "counts": {"untouched_count": 2}}


def test_telegram_duplicate_webhook_reuses_existing_queue_record(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    replies: List[str] = []
    enqueued: set = set()

    app_module._telegram_download_file = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not download duplicate"))

    async def _reply(token, chat_id, message_id, text):
        replies.append(text)

    app_module._telegram_reply = _reply
    app_module._enqueue_telegram_extraction = lambda file_id: (
        False if int(file_id) in enqueued else (enqueued.add(int(file_id)) or True)
    )
    client = browser_client(app_module.app)

    payload = {
        "update_id": 8001,
        "message": {
            "message_id": 42,
            "chat": {"id": 1},
            "document": {
                "file_id": "file_pdf",
                "file_name": "order.pdf",
                "mime_type": "application/pdf",
                "file_size": 1024,
            },
        },
    }
    first = client.post("/webhook/telegram", headers=telegram_headers(), json=payload)
    response = client.post("/webhook/telegram", headers=telegram_headers(), json=payload)

    assert first.status_code == 200
    assert first.json()["status"] == "queued"
    assert response.status_code == 200
    assert response.json()["status"] == "duplicate"
    assert response.json()["telegram_file_id"] == 1
    assert enqueued == {1}
    assert replies == []
    assert calls["create_telegram_file_record"] == []
    assert len(calls["create_or_get_telegram_intake"]) == 2
    assert calls["insert_extraction_with_rows"] == []


def test_telegram_exact_file_duplicate_is_preserved_but_not_extracted(monkeypatch, tmp_path):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    replies: List[str] = []
    enqueued: List[int] = []

    async def _download(token, file_id):
        return b"%PDF-1.7\nsame-order", {"file_path": "documents/order.pdf"}

    async def _reply(token, chat_id, message_id, text):
        replies.append(text)

    app_module._telegram_download_file = _download
    app_module._telegram_reply = _reply
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True
    stored_path = tmp_path / "order-copy.pdf"

    def _store(raw_bytes, original_filename):
        stored_path.write_bytes(raw_bytes)
        return {
            "original_filename": original_filename,
            "stored_filename": stored_path.name,
            "file_path": str(stored_path),
            "file_size": len(raw_bytes),
        }

    app_module._store_telegram_file = _store
    sha_lookup_calls: List[Dict[str, Any]] = []

    def _find_by_sha(digest, **kwargs):
        sha_lookup_calls.append({"digest": digest, "kwargs": kwargs})
        return {"id": 12, "extraction_status": "extracted"}

    app_module.find_telegram_file_by_sha256 = _find_by_sha
    client = browser_client(app_module.app)

    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 43,
                "chat": {"id": 1},
                "document": {
                    "file_id": "file_pdf_2",
                    "file_name": "order-copy.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 1024,
                },
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert enqueued == [1]
    assert calls["insert_extraction_with_rows"] == []
    assert replies == []

    outcome = asyncio.run(app_module._process_telegram_queue_job(1))

    assert outcome["status"] == "duplicate"
    assert sha_lookup_calls[0]["kwargs"] == {"exclude_file_id": 1}
    created = app_module.get_telegram_file(1)
    assert created["extraction_status"] == "duplicate"
    assert created["duplicate_status"] == "duplicate"
    assert created["duplicate_of_file_id"] == 12
    assert len(created["file_sha256"]) == 64
    assert replies == [
        "Order received ✅ Queued for extraction.",
        "Duplicate detected ⚠️ This PDF was already received.",
    ]


def test_telegram_same_filename_different_hash_queues_extraction(monkeypatch, tmp_path):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-test-token")
    enqueued: List[int] = []

    async def _download(token, file_id):
        return b"%PDF-1.7\ndifferent-content", {"file_path": "documents/order.pdf"}

    async def _reply(*args, **kwargs):
        return None

    app_module._telegram_download_file = _download
    app_module._telegram_reply = _reply
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True
    app_module.find_telegram_file_by_sha256 = lambda digest, **kwargs: None
    stored_path = tmp_path / "order.pdf"

    def _store(raw_bytes, original_filename):
        stored_path.write_bytes(raw_bytes)
        return {
            "original_filename": original_filename,
            "stored_filename": stored_path.name,
            "file_path": str(stored_path),
            "file_size": len(raw_bytes),
        }

    app_module._store_telegram_file = _store
    app_module._safe_telegram_file_path = lambda record: Path(record["file_path"])
    client = browser_client(app_module.app)

    response = client.post(
        "/webhook/telegram",
        headers=telegram_headers(),
        json={
            "message": {
                "message_id": 44,
                "chat": {"id": 1},
                "document": {
                    "file_id": "file_pdf_3",
                    "file_name": "order.pdf",
                    "mime_type": "application/pdf",
                    "file_size": 1024,
                },
            }
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert enqueued == [1]
    assert calls["create_or_get_telegram_intake"][0]["original_filename"] == "order.pdf"

    outcome = asyncio.run(
        app_module._download_telegram_queue_file(app_module.get_telegram_file(1))
    )

    assert outcome["status"] == "queued"
    created = app_module.get_telegram_file(1)
    assert created["extraction_status"] == "queued"
    assert created.get("duplicate_status", "unique") == "unique"
    assert len(created["file_sha256"]) == 64


def test_telegram_possible_duplicate_marks_file_after_creating_warning_order(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")
    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: _bundle(
        [
            {
                "order_number": "R-26-2001",
                "type": "2 VETRI 4F + 16 + 4 LOWE 24mm",
                "dimension": "600x1200",
                "position": "1-1",
                "quantity": 1,
                "area": 0.72,
            }
        ]
    )
    app_module.find_possible_duplicate_order = lambda **kwargs: {
        "id": 88,
        "status": "draft",
        "order_numbers": ["R-26-2001"],
    }

    result = app_module._extract_order_file_bytes(
        raw_bytes=b"%PDF-1.7\nedited",
        filename="edited.pdf",
        content_type="application/pdf",
        source="telegram",
        source_metadata={"telegram_file_record_id": 7},
    )

    assert result["status"] == "draft"
    assert result["duplicate_status"] == "possible_duplicate"
    assert result["draft_order_id"] == 1
    assert result["duplicate_of_order_id"] == 88
    assert calls["insert_extraction_with_rows"]
    update = calls["update_telegram_file_record"][-1]
    assert update["args"] == (7,)
    assert update["kwargs"]["linked_order_id"] == 1
    assert update["kwargs"]["extraction_status"] == "extracted"
    assert update["kwargs"]["duplicate_status"] == "possible_duplicate"


def test_telegram_queue_processes_fifo_one_at_a_time(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    events: List[str] = []

    async def _fake_process(file_id):
        events.append(f"start:{file_id}")
        await asyncio.sleep(0.01)
        events.append(f"end:{file_id}")
        return {"status": "extracted", "file_id": file_id}

    async def _run():
        with app_module._telegram_queue_lock:
            app_module._telegram_queue.clear()
            app_module._telegram_queued_ids.clear()
            app_module._telegram_queue_task = None
        app_module.TELEGRAM_EXTRACTION_CONCURRENCY = 1
        app_module._process_telegram_queue_job = _fake_process
        for file_id in [1, 2, 3, 4]:
            assert app_module._enqueue_telegram_extraction(file_id) is True
        task = app_module._telegram_queue_task
        assert task is not None
        await task

    asyncio.run(_run())

    assert events == ["start:1", "end:1", "start:2", "end:2", "start:3", "end:3", "start:4", "end:4"]


def test_telegram_queue_recovery_reenqueues_unfinished(monkeypatch):
    app_module, _calls = _load_app(monkeypatch, legacy_enabled="false")
    enqueued: List[int] = []

    app_module.list_unfinished_telegram_file_ids = lambda stale_processing_before: [10, 11]
    app_module._enqueue_telegram_extraction = lambda file_id: enqueued.append(int(file_id)) or True

    app_module._recover_telegram_extraction_queue()

    assert enqueued == [10, 11]


def test_approve_payload_client_name_is_passed_to_save(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")
    row = {
        "order_number": "R-26-0379",
        "type": "2 VETRI C.CALDO 28mm",
        "dimension": "522x1262",
        "position": "1-1",
        "quantity": 1,
        "area": 0.66,
    }
    calls: List[Dict[str, Any]] = []

    app_module.get_order_with_extraction = lambda order_id: {
        "id": order_id,
        "status": "draft",
        "rows": [row],
        "extraction": {"prepared_text": ""},
    }

    def _update_order_rows(order_id, rows, **kwargs):
        calls.append({"order_id": order_id, "rows": rows, "kwargs": kwargs})
        return {
            "id": order_id,
            "status": kwargs.get("status"),
            "client_name": kwargs.get("client_name"),
            "client": kwargs.get("client_name"),
            "rows": rows,
        }

    app_module.update_order_rows = _update_order_rows
    client = browser_client(app_module.app)
    response = client.post(
        "/orders/12/approve",
        json={"rows": [row], "client_name": "DEDA PALLATI VAZHDIM FAZA 3"},
    )

    assert response.status_code == 200
    assert calls[0]["kwargs"]["client_name"] == "DEDA PALLATI VAZHDIM FAZA 3"
    assert response.json()["order"]["client_name"] == "DEDA PALLATI VAZHDIM FAZA 3"


def test_approve_preserves_operator_confirmed_two_digit_dimension(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")
    row = {
        "order_number": "R-26-0634",
        "type": "2 VETRI 33.1SANT +18+ 4LOWE (28MM)",
        "dimension": "98x2504",
        "position": "6-1",
        "quantity": 1,
        "area": 0.25,
    }
    captured: List[Dict[str, Any]] = []

    app_module.get_order_with_extraction = lambda order_id: {
        "id": order_id,
        "status": "reviewed",
        "rows": [{**row, "dimension": ""}],
        "extraction": {"prepared_text": ""},
    }

    def _update_order_rows(order_id, rows, **kwargs):
        captured.append({"order_id": order_id, "rows": rows, "kwargs": kwargs})
        return {
            "id": order_id,
            "status": kwargs.get("status"),
            "rows": rows,
        }

    app_module.update_order_rows = _update_order_rows
    client = browser_client(app_module.app)

    response = client.post("/orders/12/approve", json={"rows": [row]})

    assert response.status_code == 200
    assert captured[0]["rows"][0]["dimension"] == "98x2504"
    assert response.json()["order"]["rows"][0]["dimension"] == "98x2504"


def test_approve_manual_override_ignores_ocr_repair_metadata(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")
    stored_row = {
        "order_number": "R-26-1005",
        "type": "2 VETRI C.CALDO 28mm",
        "dimension": "",
        "position": "1-1",
        "quantity": 1,
        "area": 0.66,
    }
    captured: List[Dict[str, Any]] = []

    app_module.get_order_with_extraction = lambda order_id: {
        "id": order_id,
        "status": "draft",
        "rows": [stored_row],
        "extraction": {"prepared_text": ""},
    }

    def _update_order_rows(order_id, rows, **kwargs):
        captured.append({"order_id": order_id, "rows": rows, "kwargs": kwargs})
        return {
            "id": order_id,
            "status": kwargs.get("status"),
            "rows": rows,
        }

    app_module.update_order_rows = _update_order_rows
    client = browser_client(app_module.app)
    response = client.post(
        "/orders/12/approve",
        json={
            "rows": [
                {
                    **stored_row,
                    "dimension": "700x900",
                    "dimension_repaired": "600x1200",
                    "raw_base64_value": {"dimension": ""},
                    "raw_ocr_value": {"dimension": "600x1200"},
                    "repaired_by": "openai_vision_page_ocr",
                }
            ]
        },
    )

    assert response.status_code == 200
    saved_row = captured[0]["rows"][0]
    assert saved_row["dimension"] == "700x900"
    assert "dimension_repaired" not in saved_row
    assert "raw_ocr_value" not in saved_row


def test_approve_legacy_client_payload_is_normalized(monkeypatch):
    app_module, _ = _load_app(monkeypatch, legacy_enabled="false")
    row = {
        "order_number": "R-26-0380",
        "type": "2 VETRI C.CALDO 28mm",
        "dimension": "522x1262",
        "position": "1-1",
        "quantity": 1,
        "area": 0.66,
    }
    captured: List[str] = []

    app_module.get_order_with_extraction = lambda order_id: {
        "id": order_id,
        "status": "draft",
        "rows": [row],
        "extraction": {"prepared_text": ""},
    }

    def _update_order_rows(order_id, rows, **kwargs):
        captured.append(kwargs.get("client_name"))
        return {
            "id": order_id,
            "status": kwargs.get("status"),
            "client_name": kwargs.get("client_name"),
            "client": kwargs.get("client_name"),
            "rows": rows,
        }

    app_module.update_order_rows = _update_order_rows
    client = browser_client(app_module.app)

    response = client.post("/orders/12/approve", json={"rows": [row], "client": "Legacy Client"})
    assert response.status_code == 200
    response = client.post("/orders/12/approve", json={"rows": [row], "clientName": "Legacy Camel Client"})
    assert response.status_code == 200

    assert captured == ["Legacy Client", "Legacy Camel Client"]


def test_legacy_ocr_not_called_when_disabled(monkeypatch):
    app_module, calls = _load_app(monkeypatch, legacy_enabled="false")

    app_module.call_llm_for_pdf_base64_visual = lambda pdf_bytes, filename: (_ for _ in ()).throw(
        RuntimeError("visual failure")
    )
    legacy_calls = {"count": 0}

    def _legacy(raw_bytes):
        legacy_calls["count"] += 1
        return {}

    app_module._extract_pdf_via_legacy_ocr = _legacy
    client = browser_client(app_module.app)
    response = client.post(
        "/extract_pdf",
        files={"file": ("failure.pdf", b"%PDF-1.7\nfailure", "application/pdf")},
    )

    assert response.status_code == 502
    assert "Base64 PDF extraction failed" in response.json()["detail"]
    assert legacy_calls["count"] == 0
    assert calls["insert_extraction_with_rows"] == []


def test_order_delete_rejects_non_draft(monkeypatch):
    app_module, _ = _load_app(monkeypatch)
    delete_calls = []
    app_module.get_order_with_extraction = lambda order_id: {
        "id": order_id,
        "status": "approved",
    }
    app_module.delete_order = lambda order_id: delete_calls.append(order_id) or True
    client = browser_client(app_module.app)

    response = client.delete("/orders/12")

    assert response.status_code == 409
    assert "Archive this order instead" in response.json()["detail"]
    assert delete_calls == []


def test_reopen_approved_order_endpoint_returns_reviewed_order_and_revision(monkeypatch):
    app_module, _calls = _load_app(monkeypatch)
    captured = []

    def _reopen(order_id, *, reason):
        captured.append({"order_id": order_id, "reason": reason})
        return {
            "id": order_id,
            "status": "reviewed",
            "rows": [],
            "reopen_revision": {"id": 7, "revision_number": 2},
        }

    app_module.reopen_order_for_correction = _reopen
    client = browser_client(app_module.app)
    response = client.post(
        "/orders/12/reopen",
        json={"reason": "Missing dimension found in preflight"},
    )

    assert response.status_code == 200
    assert captured == [{"order_id": 12, "reason": "Missing dimension found in preflight"}]
    assert response.json()["order"]["status"] == "reviewed"
    assert response.json()["revision"]["revision_number"] == 2


def test_reopen_order_endpoint_rejects_nonapproved_stage(monkeypatch):
    app_module, _calls = _load_app(monkeypatch)

    def _reject(_order_id, *, reason):
        raise ValueError(
            "Only approved orders can be reopened for correction. "
            "Orders already in production, completed, or archived stay locked."
        )

    app_module.reopen_order_for_correction = _reject
    client = browser_client(app_module.app)
    response = client.post("/orders/12/reopen", json={"reason": "Late correction request"})

    assert response.status_code == 409
    assert "Only approved orders" in response.json()["detail"]


def test_order_delete_allows_draft(monkeypatch):
    app_module, _ = _load_app(monkeypatch)
    delete_calls = []
    app_module.get_order_with_extraction = lambda order_id: {
        "id": order_id,
        "status": "draft",
    }
    app_module.delete_order = lambda order_id: delete_calls.append(order_id) or True
    client = browser_client(app_module.app)

    response = client.delete("/orders/12")

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert delete_calls == [12]


def test_order_and_row_review_ignore_similarity_but_keep_invalid_fields(monkeypatch):
    app_module, calls = _load_app(monkeypatch)
    rows = [
        {"order_number": "R-26-0781", "position": position, "type": "LOWE",
         "dimension": dimension, "quantity": 1, "area": 1.31}
        for position, dimension in [("5-1", "629x2087"), ("5-2", "629x2087"),
                                    ("11-1", "624x2092"), ("11-2", "624x2092")]
    ]
    reviewed = app_module._with_extraction_diagnostics(rows)
    assert all(row["diagnostics"]["severity"] == "ok" for row in reviewed)
    client = browser_client(app_module.app)
    response = client.post("/api/extraction/diagnose-row", json={
        "row": rows[0], "order_context": {"order_rows": rows},
    })
    assert response.status_code == 200
    assert response.json()["diagnostics"]["issues"] == []
    response = client.post("/api/extraction/diagnose-row", json={
        "row": {**rows[0], "dimension": ""}, "order_context": {"order_rows": rows},
    })
    assert response.status_code == 200
    assert "MISSING_DIMENSION" in [issue["code"] for issue in response.json()["diagnostics"]["issues"]]
    assert not calls["update_order_rows"]
    assert not calls["insert_extraction_with_rows"]
