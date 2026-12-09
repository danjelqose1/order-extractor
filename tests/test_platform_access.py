from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib
from pathlib import Path
import re
import secrets
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://danjelqose1.github.io"
UNLOCK = "/api/platform-access/unlock"
VERIFY = "/api/platform-access/session"
HEADER = "X-Platform-Session"


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "backend"))
    monkeypatch.setenv("DB_DIR", str(tmp_path))
    monkeypatch.setenv("FRONTEND_ORIGINS", ORIGIN)
    monkeypatch.setenv("ORDER_EXTRACTOR_LOAD_DOTENV", "false")
    monkeypatch.setenv("ORDER_EXTRACTOR_MCP_ENABLED", "false")
    monkeypatch.setenv("APP_KEY", secrets.token_urlsafe(32))
    monkeypatch.delenv("TELEGRAM_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("PLATFORM_ACCESS_CODE", raising=False)
    monkeypatch.delenv("PLATFORM_SESSION_SECRET", raising=False)
    for name in ("app", "db"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    access = importlib.import_module("platform_access")
    clock = SimpleNamespace(now=1_800_000_000)
    monkeypatch.setattr(access, "time", SimpleNamespace(time=lambda: clock.now))
    code = secrets.token_urlsafe(24)
    secret = secrets.token_urlsafe(32)

    @contextmanager
    def client(*, access_code=code, session_secret=secret, root_path=""):
        monkeypatch.setenv("PLATFORM_ACCESS_CODE", access_code)
        monkeypatch.setenv("PLATFORM_SESSION_SECRET", session_secret)
        sys.modules.pop("app", None)
        module = importlib.import_module("app")
        with TestClient(module.app, root_path=root_path) as api:
            yield api, module

    yield SimpleNamespace(client=client, clock=clock, access=access, code=code,
                          database=tmp_path / "platform-access.sqlite3")
    sys.modules.pop("app", None)
    sys.modules.pop("db", None)


def unlock(client, code):
    response = client.post(UNLOCK, json={"code": code}, headers={"Origin": ORIGIN})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
    assert list(response.json()) == ["token"]
    return {HEADER: response.json()["token"]}


def test_platform_routes_default_to_private(platform):
    with platform.client() as (client, module):
        exceptions = {"/", "/healthz", "/webhook/telegram", UNLOCK}
        for route in module.app.routes:
            if route.path in exceptions or route.path.startswith(("/mcp", "/.well-known/")):
                continue
            path = re.sub(r"\{[^}]+\}", "1", route.path)
            for method in route.methods or ():
                response = client.request(method, path, headers={"Origin": ORIGIN})
                assert response.status_code == 401, (method, route.path, response.text)
                assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
        assert client.get("/healthz").json() == {"ok": True}
        assert client.get("/orders", cookies={"session": "fake"}, params={"token": "A" * 43}).status_code == 401
        assert client.get("/orders", headers={HEADER: "A" * 43}).status_code == 401
        headers = unlock(client, platform.code)
        assert client.get(VERIFY, headers=headers).status_code == 204
        assert client.get("/orders", headers=headers).status_code == 200
        assert client.get("/api/history/orders", headers=headers).headers["Cache-Control"] == "no-store"
        assert client.get("/orders", headers={HEADER: headers[HEADER][:-1] + "!"}).status_code == 401
        assert client.get("/orders").status_code == 401
        assert "Set-Cookie" not in client.get(VERIFY, headers=headers).headers


def test_cors_preflight_and_direct_requests(platform):
    with platform.client() as (client, _):
        headers = {"Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": HEADER}
        assert client.options("/orders", headers={**headers, "Origin": ORIGIN}).status_code == 200
        for origin in ["null", "http://localhost:5500", "https://unknown.example"]:
            assert client.options("/orders", headers={**headers, "Origin": origin}).status_code == 400
            assert client.get("/orders", headers={"Origin": origin}).status_code == 403
        assert client.get("/orders", headers={"Origin": ORIGIN}).status_code == 401
        assert client.get("/orders").status_code == 401


def test_incorrect_attempts_are_throttled_and_survive_restarts(platform):
    with platform.client() as (client, _):
        malformed = client.post(UNLOCK, content=b'{"code":"\\ud800"}',
                                headers={"Content-Type": "application/json"})
        assert malformed.status_code == 400
        assert client.post(UNLOCK, content=b"x" * 4097,
                           headers={"Content-Type": "application/json"}).status_code == 413
        for _ in range(platform.access.CLIENT_LIMIT):
            wrong = client.post(UNLOCK, json={"code": "incorrect"})
            assert wrong.status_code == 401
            assert wrong.json() == {"detail": "PLATFORM_INCORRECT_CODE"}
    with platform.client() as (client, _):
        throttled = client.post(UNLOCK, json={"code": platform.code},
                                headers={"X-Forwarded-For": "203.0.113.7"})
        assert throttled.status_code == 429
        assert int(throttled.headers["Retry-After"]) > 0
        platform.clock.now += platform.access.ATTEMPT_WINDOW
        unlock(client, platform.code)


def test_concurrent_attempts_respect_client_and_global_limits(platform, monkeypatch):
    monkeypatch.setattr(platform.access, "SERVICE_LIMIT", 12)
    store = platform.access.SessionStore(platform.database, platform.code, secrets.token_urlsafe(32))
    with ThreadPoolExecutor(max_workers=8) as pool:
        first = list(pool.map(store.reserve_attempt, ["same-client"] * 20))
        diverse = list(pool.map(store.reserve_attempt, [f"client-{i}" for i in range(20)]))
    assert first.count(0) == platform.access.CLIENT_LIMIT
    assert diverse.count(0) == 12 - platform.access.CLIENT_LIMIT


def test_restart_rolling_expiry_and_server_side_revocation(platform):
    with platform.client() as (client, _):
        headers = unlock(client, platform.code)
        assert headers[HEADER].encode() not in platform.database.read_bytes()
    platform.clock.now += 364 * 86400
    with platform.client() as (client, _):
        assert client.get(VERIFY, headers=headers).status_code == 204
        with sqlite3.connect(platform.database) as db:
            assert db.execute("SELECT expires_at FROM sessions").fetchone()[0] == (
                platform.clock.now + platform.access.SESSION_LIFETIME
            )
        platform.clock.now += 2 * 86400
        assert client.get(VERIFY, headers=headers).status_code == 204
        platform.clock.now += platform.access.SESSION_LIFETIME
        assert client.get(VERIFY, headers=headers).status_code == 401
        headers = unlock(client, platform.code)
        with sqlite3.connect(platform.database) as db:
            db.execute("DELETE FROM sessions")
        assert client.get(VERIFY, headers=headers).status_code == 401


@pytest.mark.parametrize("change", ["access_code", "session_secret"])
def test_rotated_credentials_revoke_tokens_even_if_original_is_restored(platform, change):
    with platform.client() as (client, _):
        original = unlock(client, platform.code)
    replacement = secrets.token_urlsafe(32)
    with platform.client(**{change: replacement}) as (client, _):
        assert client.get(VERIFY, headers=original).status_code == 401
        if change == "access_code":
            assert client.post(UNLOCK, json={"code": platform.code}).status_code == 401
            unlock(client, replacement)
    with platform.client() as (client, _):
        assert client.get(VERIFY, headers=original).status_code == 401
        unlock(client, platform.code)


@pytest.mark.parametrize("missing", [{"access_code": ""}, {"session_secret": ""}, {"session_secret": "short"}])
def test_missing_configuration_fails_closed_without_blocking_integrations(platform, missing, monkeypatch):
    telegram_secret = secrets.token_urlsafe(32)
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", telegram_secret)
    with platform.client(**missing) as (client, module):
        assert client.get("/orders").status_code == 503
        assert client.post(UNLOCK, json={"code": platform.code}).status_code == 503
        assert client.get("/healthz").status_code == 200
        machine = {"X-App-Key": module.APP_KEY}
        assert client.post("/extract", json={}, headers=machine).status_code == 422
        assert client.get("/orders", headers=machine).status_code == 503
        assert client.post("/webhook/telegram", json={}).status_code == 401
        assert client.post("/webhook/telegram", json={}, headers={
            "X-Telegram-Bot-Api-Secret-Token": telegram_secret,
        }).status_code == 200


def test_mcp_boundary_stays_independent_and_webhook_requires_secret(platform):
    with platform.client(root_path="/prefix") as (client, _):
        headers = unlock(client, platform.code)
        assert client.post("/prefix/mcp", headers=headers, json={}).status_code in {401, 503}
        assert client.get("/prefix/mcp/artifacts/example", headers=headers).status_code in {401, 503}
        assert client.post("/webhook/telegram", headers=headers, json={}).status_code == 401
        assert client.post("/api/production-sheets/preview", json={}, headers=headers).status_code == 422
