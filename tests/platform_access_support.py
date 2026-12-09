"""Authenticate browser or Telegram requests in functional tests."""
import os

from fastapi.testclient import TestClient


def sign_in(client):
    response = client.post("/api/platform-access/unlock", json={"code": os.environ["PLATFORM_ACCESS_CODE"]})
    assert response.status_code == 200, response.text
    client.headers["X-Platform-Session"] = response.json()["token"]


def browser_client(app):
    client = TestClient(app)
    sign_in(client)
    return client


def telegram_headers():
    return {"X-Telegram-Bot-Api-Secret-Token": os.environ["TELEGRAM_WEBHOOK_SECRET"]}
