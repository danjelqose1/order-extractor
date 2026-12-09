# Order Extractor private access

GitHub Pages serves the public static application from `docs/`. Render verifies the private access code and protects the platform APIs. The checked-in browser app has no Auth0 login flow. The existing Auth0 integration is on MCP, where bearer validation, identity mapping, scopes, and role checks still apply. The platform session grants the browser the same application access the browser previously had.

## Render configuration

| Environment variable | Value |
| --- | --- |
| `PLATFORM_ACCESS_CODE` | A high-entropy shared code generated in a password manager. A random token with at least 128 bits of entropy is appropriate. The code is case-sensitive and spaces are significant. |
| `PLATFORM_SESSION_SECRET` | An independent random secret of at least 32 bytes. Use the output of a password manager or generate 32 random bytes encoded as URL-safe text. |
| `FRONTEND_ORIGINS` | The exact HTTPS origin of the Pages site, currently `https://danjelqose1.github.io`. Separate approved origins with commas and omit paths and trailing slashes. |
| `DB_DIR` | The existing writable Render persistent-disk directory. The gate adds `platform-access.sqlite3` there. |
| `TELEGRAM_WEBHOOK_SECRET` | If the Telegram webhook is in use, keep its configured secret and confirm the registered webhook sends the matching `X-Telegram-Bot-Api-Secret-Token` header. |

Set the two gate secret values in the Render Environment UI. Keep them out of GitHub settings, build configuration, command history, URLs, and request logs. Existing Render start commands, Auth0 configuration, database files and MCP settings stay in place. Use disposable values in local tests.

## Request and session handling

- The frontend checks the session before mounting the dashboard or loading its scripts. GitHub Pages can still serve the source. Production API requests send `X-Platform-Session` only to the pinned Render origin and reject redirects.
- Render compares fixed-length digests in constant time. The login endpoint limits attempts to eight per client and 200 per service in a 15-minute window. The limits use shared SQLite state across workers on the same disk and survive restarts. Client identity comes from the ASGI peer after trusted proxy handling. Confirm Render's forwarding behavior. If Uvicorn sees only a proxy address, users behind it will share the per-client bucket. Avoid settings that trust forwarded addresses from arbitrary peers.
- Successful login issues a 256-bit random bearer token. Render stores an HMAC of the token, a credential generation and the expiration. A valid request extends expiration to 365 days from use, with renewal writes at most once per day. Expired sessions require the code again. A code or secret change selects a new generation and removes older sessions at startup. A Render restart with the same credentials and persistent disk preserves authorization.
- The middleware protects browser APIs, direct file routes, event streams, and API documentation by default. Health and OAuth discovery contain public metadata. MCP retains its own existing authentication. Factory Assistant still requires its separate access key after the browser unlocks. A configured `X-App-Key` still works on the legacy routes that already accepted it. Telegram webhook intake requires its own configured header. Clients of the Telegram event stream should use the existing `X-App-Key` header, since the query argument was removed.
- The Pages and Render origins share no cookies. The browser persists only the bearer token for gate authorization. File and event requests use headers, and document preview uses temporary blob URLs. Browser storage clearing removes local authorization. Server-side deletion of a session or changing either credential revokes the token on the server. Connected Telegram streams reconnect and revalidate approximately every two minutes.

## Browser trade-offs

Browser JavaScript can read the long-lived token. An XSS flaw, untrusted code executing on the Pages origin, or a browser extension with site access could copy it and replay it until expiry or revocation. The Pages page uses a Content Security Policy that blocks inline scripts and eval, limits script and network origins, pins existing PDF library versions, and applies integrity checking to PDF-lib. Bootstrap renders login messages as text. Keep all projects on the Pages origin trusted. History and Analysis caches now live only in page memory, so those caches are lost on reload. The existing invoice migration still reads any legacy, unsynced browser drafts after unlock. Data previously downloaded or stored on a device remains accessible to someone who can read that device. A browser that blocks or evicts site storage requires the code again.

## Deploy

1. Verify the gate and integration suites with disposable credentials, then complete a physical iPhone Safari smoke test against a staging or local release candidate. Use the site's ordinary browsing mode with cross-site tracking prevention enabled.
2. Confirm Render uses the existing persistent disk and verify the Telegram webhook secret if applicable. In Render, add the gate secrets and explicit Pages origin from the table.
3. Release the Render backend and the matching GitHub Pages build in the same maintenance window. The old frontend cannot authorize against the new backend. The new frontend cannot verify sessions against the old backend. Keep the existing GitHub Pages source directory and Render start command.
4. Check `GET /healthz` returns 200 and a direct request to `GET /orders` without a session returns 401. Use a fresh browser profile to check that no platform content appears while the gate is locked, then enter the code and verify refresh and browser restart. Check current Auth0/ChatGPT access with an authorized account and exercise any deployed Telegram or legacy API client.
5. To revoke browser sessions, change the access code or rotate the session secret and redeploy Render. Test an already authorized browser before distributing the new code.

## Rollback

Roll both GitHub Pages and Render back to the same prior release. This restores the prior browser API access behavior, so obtain approval for that change before rolling back in production. Leave application data and integration secrets intact. The prior build ignores `platform-access.sqlite3` and the two new variables. Rotate `PLATFORM_SESSION_SECRET` before re-enabling the gate if old browser sessions should be revoked.

## Local verification

Run the access and MCP regression tests with `python -m pytest tests/test_platform_access.py tests/test_mcp_oauth.py tests/test_mcp_platform.py`. For the end-to-end browser test, serve `docs/` at `http://127.0.0.1:5500` and run the FastAPI app at `http://127.0.0.1:5055` against a temporary `DB_DIR`. Set `FRONTEND_ORIGINS=http://127.0.0.1:5500` and use disposable gate values. With Playwright available, run `node tests/test_platform_access_browser.cjs` with `PLATFORM_TEST_CODE` set to the same disposable code. Set `PLATFORM_TEST_WEBKIT=1` to run that script with the iPhone 13 WebKit profile.
