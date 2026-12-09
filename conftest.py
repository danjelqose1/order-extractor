import secrets

import pytest


@pytest.fixture
def browser_access(tmp_path, monkeypatch):
    """Configure a disposable gate for existing browser-API feature tests."""
    monkeypatch.setenv("DB_DIR", str(tmp_path))
    monkeypatch.setenv("ORDER_EXTRACTOR_LOAD_DOTENV", "false")
    monkeypatch.setenv("PLATFORM_ACCESS_CODE", secrets.token_urlsafe(24))
    monkeypatch.setenv("PLATFORM_SESSION_SECRET", secrets.token_urlsafe(32))
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", secrets.token_urlsafe(32))
