# IntelliDocs Security & Multi-Tenant Isolation

## Tenant Boundaries
- **Physical Storage Isolation**: Each personal user's FAISS index, `index_manifest.json`, and conversation JSON files are stored under `backend/user_data/<user_id>/`, and OAuth tokens under `backend/tokens/<user_id>_token.json`.
- **Fail-Closed Authorization**: In `APP_MODE=personal`, `verify_session_access()` (`backend/api.py`) enforces HMAC-SHA256 signed session tokens (`uid`, `mode`, `exp`, `sub`) on all private endpoints (`/api/conversations`, `/api/conversation/*`, `/api/chat`, `/api/sync`).
- **OAuth Transaction Integrity**: `POST /api/login` requires an unclaimed, completed OAuth `tx_id` (or valid existing `session_token`); email-only login cannot bypass OAuth.
- **BM25 Cache Isolation**: `_BM25_CACHE` (`backend/retrieval_pipeline.py`) is an LRU-bounded `OrderedDict` (max 32) keyed by `(tenant_id, doc_count, sha256_content_digest)`.

## Known Limitations
- Installed-app loopback OAuth (`http://localhost:<port>/`) is for local development; public multi-user hosting requires a registered web-server OAuth callback URL.
- Google Drive permission revocation is reflected on the next `/api/sync` run rather than in real time.
