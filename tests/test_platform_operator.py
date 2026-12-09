from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

from fastapi.testclient import TestClient
from tests.platform_access_support import sign_in
import httpx
from openai import OpenAI
import pytest


TOKEN = "assistant-fixture-key-only-12345678901234"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Origin": "http://127.0.0.1:5500"}


@pytest.fixture
def operator(tmp_path, monkeypatch, browser_access):
    monkeypatch.setenv("FRONTEND_ORIGINS", HEADERS["Origin"])
    monkeypatch.setenv("DB_DIR", str(tmp_path))
    monkeypatch.setenv("ORDER_EXTRACTOR_LOAD_DOTENV", "false")
    monkeypatch.setenv("ORDER_EXTRACTOR_MCP_ENABLED", "false")
    monkeypatch.setenv("ENABLE_PLATFORM_OPERATOR", "true")
    monkeypatch.setenv("PLATFORM_OPERATOR_ACCESS_KEY", TOKEN)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key-with-no-network")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    for name in ("app", "db", "platform_operator", "workspace_service", "workspace_agent"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    app = importlib.import_module("app")
    module = importlib.import_module("platform_operator")
    with TestClient(app.app) as client:
        sign_in(client)
        yield app, module, client


def page(panel="tabManualOrders", controls=(), **values):
    return dict(id=str(uuid.uuid4()), panel=panel, title="Manual Orders", text="Visible factory data",
                controls=list(controls), **values)


class Call:
    type = "function_call"

    def __init__(self, name, **args):
        self.call_id = "call_" + uuid.uuid4().hex
        self.name, self.arguments = name, json.dumps(args)

    def model_dump(self, **kwargs):
        return dict(type=self.type, call_id=self.call_id, name=self.name, arguments=self.arguments)


def model(monkeypatch, module, *steps):
    remaining = iter(steps)
    received = []

    def next_response(items):
        received.append(list(items))
        step = next(remaining)
        return SimpleNamespace(output=[step] if isinstance(step, Call) else [], output_text=step if isinstance(step, str) else "")

    monkeypatch.setattr(module, "_call_model", next_response)
    return received


def start(client, view=None, **values):
    response = client.post("/api/operator/runs", headers=HEADERS, json={
        "message": "Please work on my order", "page": view or page(), **values,
    })
    assert response.status_code == 200, response.text
    return response.json()


def resume(client, state, decision, view=None):
    return client.post(f"/api/operator/runs/{state['id']}/continue", headers=HEADERS, json={
        "pending_id": state["pending"]["id"], "decision": decision, "page": view or page(),
        "page_result": "Observed the resulting page.",
    })


def test_operator_has_independent_opt_in_and_origin_bound_key(operator, monkeypatch):
    _, _, client = operator
    assert client.get("/api/features").json()["platform_operator"] is True
    assert client.get("/api/operator/session").status_code == 401
    assert client.get("/api/operator/session", headers={**HEADERS, "Origin": "https://outside.example"}).status_code == 403
    assert client.get("/api/operator/session", headers={**HEADERS, "Origin": "null"}).status_code == 403
    assert client.get("/api/operator/session", headers=HEADERS).json() == {"ready": True}
    assert client.get("/api/operator/artifacts/no-id").status_code == 401
    monkeypatch.setenv("ENABLE_PLATFORM_OPERATOR", "false")
    assert client.get("/api/operator/session", headers=HEADERS).status_code == 404


def test_operator_draft_edit_is_versioned_and_approval_requires_a_separate_decision(operator, monkeypatch):
    app, module, client = operator
    saved = app.db_module.create_manual_order(dict(client_name="Aureli", order_number="M-001", order_date="2026-12-06",
        rows=[dict(width_mm=900, height_mm=500, quantity=1, position="A", glass_type="4F")]))
    order_id = f"manual:{saved['id']}"
    row_id = saved["rows"][0]["id"]
    received = model(monkeypatch, module, Call("get_manual_order", order_id=order_id),
        Call("edit_manual_order_draft_rows", order_id=order_id, expected_version=module.PlatformService(
            app.db_module, app._load_price_config, app.INVOICES_PATH)._view(order_id)["version"], edits=[dict(row_id=row_id, height_mm=685)]),
        "Saved draft height 685 mm")
    state = start(client, page(order_id=order_id), allow_routine_writes=True)
    assert state["message"] == "Saved draft height 685 mm"
    assert state["actions"][0]["name"] == "edit_manual_order_draft_rows"
    assert app.db_module.get_manual_order(saved["id"])["rows"][0]["height_mm"] == 685
    updated = json.loads(received[2][-1]["output"])["data"]

    model(monkeypatch, module, Call("approve_order", order_id=order_id, expected_version=updated["version"], confirmed=True), "Approved")
    pending = start(client, page(order_id=order_id), allow_routine_writes=True)
    assert pending["pending"]["kind"] == "backend"
    assert pending["pending"]["arguments"] == {"order_id": order_id}
    assert app.db_module.get_manual_order(saved["id"])["status"] == "draft"
    assert resume(client, pending, "observed").status_code == 422
    assert resume(client, pending, "apply").json()["message"] == "Approved"
    assert app.db_module.get_manual_order(saved["id"])["status"] == "approved"
    assert resume(client, pending, "apply").status_code in {404, 409}


def test_operator_operates_only_known_page_controls_and_reads_fresh_observation(operator, monkeypatch):
    _, module, client = operator
    received = model(monkeypatch, module, Call("operate_page", steps=[{"control_id": 7}]),
        Call("operate_page", steps=[{"control_id": 1}]), Call("operate_page", steps=[{"control_id": 2, "value": "52"}]), "Done")
    initial = page(panel="tabExtract", controls=[dict(id=1, label="Fletë-Dalje", kind="navigate")])
    state = start(client, initial)
    assert "no longer" in received[1][-1]["output"]
    assert state["pending"]["automatic"] is True
    flete = page(panel="tabFleteDalje", controls=[dict(id=2, label="Quantity", kind="fill")])
    state = resume(client, state, "observed", flete).json()
    assert state["pending"]["kind"] == "page"
    assert state["pending"]["steps"] == [dict(control_id=2, kind="fill", label="Quantity", context="", value="52")]
    declined = resume(client, state, "decline", flete).json()
    assert declined["message"] == "Stopped at the action you declined."
    assert len(received) == 3


def test_operator_sends_real_responses_api_tool_contract(operator, monkeypatch):
    _, _, client = operator
    import llm

    requests = []

    def provider(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            item = dict(id="fc_fixture", type="function_call", status="completed", call_id="call_fixture",
                        name="get_platform_summary", arguments="{}")
        else:
            item = dict(id="msg_fixture", type="message", role="assistant", status="completed",
                        content=[dict(type="output_text", text="I checked the factory summary.", annotations=[])])
        return httpx.Response(200, json=dict(id="resp_fixture", object="response", created_at=1,
                              status="completed", model="gpt-6.2-sol", output=[item], tool_choice="auto", tools=[],
                              parallel_tool_calls=False))

    with OpenAI(api_key="fixture", http_client=httpx.Client(transport=httpx.MockTransport(provider))) as model_client:
        monkeypatch.setattr(llm, "get_client", lambda: model_client)
        result = start(client)
    assert result["message"] == "I checked the factory summary."
    assert len(requests) == 2 and not requests[0]["store"]
    assert any(tool["name"] == "operate_page" for tool in requests[0]["tools"])
    assert requests[1]["input"][-1]["type"] == "function_call_output"
    assert requests[1]["input"][-1]["call_id"] == "call_fixture"
    assert json.loads(requests[1]["input"][-1]["output"])["data"]["draft_count"] == 0
