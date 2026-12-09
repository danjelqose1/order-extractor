"""Browser access boundary and durable sessions for the Render service."""
from contextlib import closing
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import sqlite3
from threading import Lock
import time

from starlette.concurrency import run_in_threadpool
from starlette._utils import get_route_path
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

SESSION_HEADER = "X-Platform-Session"
SESSION_LIFETIME = 365 * 86400
RENEW_INTERVAL = 86400
ATTEMPT_WINDOW = 900
CLIENT_LIMIT = 8
SERVICE_LIMIT = 200
UNLOCK_PATH = "/api/platform-access/unlock"
SESSION_PATH = "/api/platform-access/session"
MAX_BODY = 4096
PUBLIC_READS = {"/", "/healthz", "/.well-known/oauth-protected-resource",
                "/.well-known/oauth-protected-resource/mcp"}
# Only methods that already accepted APP_KEY, plus the existing SSE header.
APP_KEY_ROUTES = {
    ("POST", path) for path in (
        "/extract", "/extract_pdf", "/extract-pdf", "/api/pdf-editor/native-text-replace",
        "/api/production-sheets/preview", "/api/production-sheets/ai",
        "/api/production-sheets/feedback", "/api/production-sheets/voice/session",
        "/api/production-sheets/voice/turn", "/api/production-sheets/voice/close",
    )
} | {("GET", "/events/telegram-files")}


def matches_secret(supplied: str, expected: str) -> bool:
    return hmac.compare_digest(hashlib.sha256(supplied.encode()).digest(),
                               hashlib.sha256(expected.encode()).digest())


def no_store(**headers):
    return {"Cache-Control": "no-store", **headers}


def error(status, code, **headers):
    return JSONResponse({"detail": code}, status_code=status, headers=no_store(**headers))


def client_bucket(client) -> str:
    # Use the ASGI peer after the server's trusted proxy handling. Raw forwarding
    # headers can be supplied by the caller.
    try:
        address = ipaddress.ip_address(client.host)
        if isinstance(address, ipaddress.IPv6Address):
            return str(address.ipv4_mapped or ipaddress.ip_network(f"{address}/64", strict=False))
        return str(address)
    except (AttributeError, ValueError):
        return "unknown"


class SessionStore:
    def __init__(self, path, code, secret):
        self.path = path
        self.code = code
        self.secret = secret.encode()
        self.generation = self.digest(b"generation", code)
        self.initialized = False
        self.lock = Lock()

    def digest(self, purpose, value):
        return hmac.digest(self.secret, purpose + b"\0" + value.encode(), "sha256")

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=3)
        try:
            if not self.initialized:
                with self.lock:
                    if not self.initialized:
                        with connection:
                            connection.execute("""
                                CREATE TABLE IF NOT EXISTS sessions (
                                    token_hash BLOB PRIMARY KEY,
                                    generation BLOB NOT NULL,
                                    expires_at INTEGER NOT NULL
                                )
                            """)
                            connection.execute("""
                                CREATE TABLE IF NOT EXISTS attempts (
                                    bucket TEXT PRIMARY KEY,
                                    expires_at INTEGER NOT NULL,
                                    count INTEGER NOT NULL
                                )
                            """)
                            connection.execute("DELETE FROM sessions WHERE generation != ?", (self.generation,))
                        self.initialized = True
            return connection
        except BaseException:
            connection.close()
            raise

    def reserve_attempt(self, bucket):
        now = int(time.time())
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM attempts WHERE expires_at <= ?", (now,))
            keys = (bucket, "service")
            counts = {
                key: (expires_at, count)
                for key, expires_at, count in db.execute(
                    "SELECT bucket, expires_at, count FROM attempts WHERE bucket IN (?, ?)", keys
                )
            }
            retry_after = max(
                (counts[key][0] - now for key, limit in zip(keys, (CLIENT_LIMIT, SERVICE_LIMIT))
                 if key in counts and counts[key][1] >= limit),
                default=0,
            )
            if not retry_after:
                db.executemany("""
                    INSERT INTO attempts VALUES (?, ?, 1)
                    ON CONFLICT(bucket) DO UPDATE SET count = count + 1
                """, [(key, now + ATTEMPT_WINDOW) for key in keys])
            return retry_after

    def issue(self):
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                       (self.digest(b"token", token), self.generation, now + SESSION_LIFETIME))
        return token

    def validate(self, token):
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            return False
        token_hash = self.digest(b"token", token)
        now = int(time.time())
        with closing(self.connect()) as db, db:
            row = db.execute("SELECT expires_at FROM sessions WHERE token_hash = ? AND generation = ?",
                             (token_hash, self.generation)).fetchone()
            if not row or row[0] <= now:
                return False
            # At most one write per day for an active browser. Conditions also
            # prevent a concurrent request from renewing an expired/deleted row.
            threshold = now + SESSION_LIFETIME - RENEW_INTERVAL
            if row[0] <= threshold:
                db.execute("""
                    UPDATE sessions SET expires_at = ?
                    WHERE token_hash = ? AND generation = ?
                    AND expires_at > ? AND expires_at <= ?
                """, (now + SESSION_LIFETIME, token_hash, self.generation, now, threshold))
            return True


class PlatformAccess:
    def __init__(self, app, *, data_dir, app_key, origins):
        self.app = app
        self.app_key = app_key
        self.origins = origins
        code = os.environ.get("PLATFORM_ACCESS_CODE", "")
        secret = os.environ.get("PLATFORM_SESSION_SECRET", "")
        self.sessions = (
            SessionStore(data_dir / "platform-access.sqlite3", code, secret)
            if code.strip() and len(code.encode()) <= 1024 and len(secret.strip().encode()) >= 32
            else None
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" and self.sessions:
            # Invalidate older generations even if the new code sees no traffic.
            try:
                await run_in_threadpool(self.initialize_store)
            except sqlite3.Error:
                # Keep the independently authenticated integrations available.
                # Browser endpoints retry initialization and fail closed on error.
                pass
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        # Resolve the same path as the Starlette router, including ASGI mounts.
        path = get_route_path(scope)
        method = scope["method"]
        if (method in {"GET", "HEAD"} and path in PUBLIC_READS) or path == "/mcp" or path.startswith("/mcp/"):
            return await self.app(scope, receive, send)
        if path == "/webhook/telegram" and method == "POST":
            return await self.app(scope, receive, send)

        request = Request(scope, receive)
        origin = request.headers.get("origin")
        if origin and origin not in self.origins:
            return await error(403, "PLATFORM_ORIGIN_DENIED")(scope, receive, send)

        expected = self.app_key()
        # A configured machine credential keeps its original route scope.
        if (method, path) in APP_KEY_ROUTES and expected and matches_secret(
            request.headers.get("x-app-key", ""), expected
        ):
            return await self.app(scope, receive, lambda message: self.send_private(send, message))

        if not self.sessions:
            return await error(503, "PLATFORM_ACCESS_UNAVAILABLE")(scope, receive, send)

        try:
            if path == UNLOCK_PATH and method == "POST":
                result = await self.unlock(request)
            elif not await run_in_threadpool(self.sessions.validate, request.headers.get(SESSION_HEADER, "")):
                result = error(401, "PLATFORM_ACCESS_REQUIRED")
            elif path == SESSION_PATH and method == "GET":
                result = Response(status_code=204, headers=no_store())
            else:
                result = None
        except sqlite3.Error:
            result = error(503, "PLATFORM_ACCESS_UNAVAILABLE")
        if result is not None:
            return await result(scope, receive, send)
        scope.setdefault("state", {})["platform_authorized"] = True
        return await self.app(scope, receive, lambda message: self.send_private(send, message))

    def initialize_store(self):
        with closing(self.sessions.connect()):
            pass

    @staticmethod
    async def send_private(send, message):
        if message["type"] == "http.response.start":
            headers = MutableHeaders(scope=message)
            headers["Cache-Control"] = "no-store"
            headers["X-Content-Type-Options"] = "nosniff"
        await send(message)

    async def unlock(self, request):
        if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/json":
            return error(415, "PLATFORM_INVALID_REQUEST")
        payload = bytearray()
        try:
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_BODY:
                    return error(413, "PLATFORM_INVALID_REQUEST")
                payload.extend(chunk)
            code = json.loads(payload).get("code")
            if not isinstance(code, str) or len(code.encode()) > 1024:
                return error(400, "PLATFORM_INVALID_REQUEST")
        except (ValueError, AttributeError, RecursionError, ClientDisconnect):
            return error(400, "PLATFORM_INVALID_REQUEST")
        retry = await run_in_threadpool(self.sessions.reserve_attempt, client_bucket(request.client))
        if retry:
            return error(429, "PLATFORM_RATE_LIMITED", **{"Retry-After": str(retry)})
        if not matches_secret(code, self.sessions.code):
            return error(401, "PLATFORM_INCORRECT_CODE")
        token = await run_in_threadpool(self.sessions.issue)
        return JSONResponse({"token": token}, headers=no_store())
