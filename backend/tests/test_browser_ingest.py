import math
import json
import time
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api
import ingest_manager as im


def _unit_vec(dims: int = 384) -> list:
    v = [0.0] * dims
    v[0] = 0.6
    v[1] = 0.8
    return v


def test_browser_ingest_full_lifecycle_and_manifest(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    monkeypatch.setattr(
        api,
        "load_documents",
        lambda uid: [
            Document(page_content="NeuroRoute routes LLMs efficiently.", metadata={"file_id": "f1", "file_name": "nr.md"})
        ],
    )

    token_a = api._sign_session_token("alice@example.com", mode="personal")
    headers_a = {"Authorization": f"Bearer {token_a}"}
    client = TestClient(api.app)

    # 1. Start
    r_start = client.post("/api/ingest/start", json={"email": "alice@example.com"}, headers=headers_a)
    assert r_start.status_code == 200
    d_start = r_start.json()
    tx_id = d_start["transaction_id"]
    assert d_start["total_chunks"] >= 1
    assert d_start["expected_fingerprint"] == im.BROWSER_EMBEDDING_FINGERPRINT

    # 2. Batch
    r_batch = client.get(f"/api/ingest/{tx_id}/batch", params={"email": "alice@example.com", "offset": 0, "limit": 8}, headers=headers_a)
    assert r_batch.status_code == 200
    items = r_batch.json()["items"]
    assert len(items) == d_start["total_chunks"]

    # 3. Submit vectors (idempotent repeat succeeds)
    vec = _unit_vec(384)
    payload = {
        "email": "alice@example.com",
        "fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT,
        "items": [{"chunk_id": it["chunk_id"], "vector": vec} for it in items],
    }
    r_vec = client.post(f"/api/ingest/{tx_id}/vectors", json=payload, headers=headers_a)
    assert r_vec.status_code == 200
    assert r_vec.json()["status"] == "ready_to_commit"

    r_vec_dup = client.post(f"/api/ingest/{tx_id}/vectors", json=payload, headers=headers_a)
    assert r_vec_dup.status_code == 200

    # 4. Commit
    r_commit = client.post(f"/api/ingest/{tx_id}/commit", json={"email": "alice@example.com"}, headers=headers_a)
    assert r_commit.status_code == 200
    assert r_commit.json()["status"] == "committed"

    manifest = json.loads((tmp_path / "user_data" / "alice@example.com" / "faiss_index" / "index_manifest.json").read_text())
    assert manifest["browser_fingerprint"] == im.BROWSER_EMBEDDING_FINGERPRINT
    assert manifest["embedding_revision"] == im.BROWSER_EMBEDDING_REVISION
    assert api.sessions["alice@example.com"]["vectorstore"] is not None


def test_browser_ingest_security_and_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    monkeypatch.setattr(
        api,
        "load_documents",
        lambda uid: [Document(page_content="Test doc.", metadata={"file_id": "f1", "file_name": "t.md"})],
    )

    token_a = api._sign_session_token("alice@example.com", mode="personal")
    token_b = api._sign_session_token("bob@example.com", mode="personal")
    client = TestClient(api.app)

    # Unauthenticated -> 401
    assert client.post("/api/ingest/start", json={"email": "alice@example.com"}).status_code == 401

    tx_id = client.post("/api/ingest/start", json={"email": "alice@example.com"}, headers={"Authorization": f"Bearer {token_a}"}).json()["transaction_id"]
    cid = client.get(f"/api/ingest/{tx_id}/batch", params={"email": "alice@example.com"}, headers={"Authorization": f"Bearer {token_a}"}).json()["items"][0]["chunk_id"]

    # Cross-user access -> 404/403
    assert client.get(f"/api/ingest/{tx_id}/status", params={"email": "bob@example.com"}, headers={"Authorization": f"Bearer {token_b}"}).status_code in (403, 404)

    # Fingerprint mismatch -> 400
    assert client.post(
        f"/api/ingest/{tx_id}/vectors",
        json={"email": "alice@example.com", "fingerprint": "wrong", "items": [{"chunk_id": cid, "vector": _unit_vec(384)}]},
        headers={"Authorization": f"Bearer {token_a}"},
    ).status_code == 400

    # Wrong dimension -> 400
    assert client.post(
        f"/api/ingest/{tx_id}/vectors",
        json={"email": "alice@example.com", "fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT, "items": [{"chunk_id": cid, "vector": [1.0, 0.0]}]},
        headers={"Authorization": f"Bearer {token_a}"},
    ).status_code == 400

    # Unnormalized vector -> 400
    assert client.post(
        f"/api/ingest/{tx_id}/vectors",
        json={"email": "alice@example.com", "fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT, "items": [{"chunk_id": cid, "vector": [2.0] + [0.0] * 383}]},
        headers={"Authorization": f"Bearer {token_a}"},
    ).status_code == 400

    # Unknown chunk_id -> 400
    assert client.post(
        f"/api/ingest/{tx_id}/vectors",
        json={"email": "alice@example.com", "fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT, "items": [{"chunk_id": "fake_id", "vector": _unit_vec(384)}]},
        headers={"Authorization": f"Bearer {token_a}"},
    ).status_code == 400

    # Incomplete commit -> 400
    assert client.post(
        f"/api/ingest/{tx_id}/commit",
        json={"email": "alice@example.com"},
        headers={"Authorization": f"Bearer {token_a}"},
    ).status_code == 400

    # Cancel -> 200, then commit -> 409
    assert client.delete(f"/api/ingest/{tx_id}", params={"email": "alice@example.com"}, headers={"Authorization": f"Bearer {token_a}"}).status_code == 200
    assert client.post(f"/api/ingest/{tx_id}/commit", json={"email": "alice@example.com"}, headers={"Authorization": f"Bearer {token_a}"}).status_code == 409


def test_browser_ingest_limits_expiration_and_concurrency(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    monkeypatch.setattr(
        api,
        "load_documents",
        lambda uid: [Document(page_content=f"Doc {i}", metadata={"file_id": f"f{i}", "file_name": f"d{i}.md"}) for i in range(3)],
    )

    token_a = api._sign_session_token("alice@example.com", mode="personal")
    expired_a = api._sign_session_token("alice@example.com", mode="personal", ttl_seconds=-10)
    headers_a = {"Authorization": f"Bearer {token_a}"}
    client = TestClient(api.app)

    # Expired session -> 401
    assert client.post("/api/ingest/start", json={"email": "alice@example.com"}, headers={"Authorization": f"Bearer {expired_a}"}).status_code == 401

    # Path traversal in tx_id -> 400
    assert client.get("/api/ingest/..%2Fevil/status", params={"email": "alice@example.com"}, headers=headers_a).status_code in (400, 404)

    # Max active transactions limit (3) -> 4th returns 429
    tx_ids = []
    for _ in range(3):
        r = client.post("/api/ingest/start", json={"email": "alice@example.com"}, headers=headers_a)
        assert r.status_code == 200
        tx_ids.append(r.json()["transaction_id"])
    assert client.post("/api/ingest/start", json={"email": "alice@example.com"}, headers=headers_a).status_code == 429

    # Oversized batch (>32) -> 400
    assert client.post(
        f"/api/ingest/{tx_ids[0]}/vectors",
        json={
            "email": "alice@example.com",
            "fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT,
            "items": [{"chunk_id": f"c{i}", "vector": _unit_vec(384)} for i in range(33)],
        },
        headers=headers_a,
    ).status_code == 400

    # Concurrent commit: only one succeeds (200), second gets 409
    items = client.get(f"/api/ingest/{tx_ids[0]}/batch", params={"email": "alice@example.com"}, headers=headers_a).json()["items"]
    client.post(
        f"/api/ingest/{tx_ids[0]}/vectors",
        json={"email": "alice@example.com", "fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT, "items": [{"chunk_id": it["chunk_id"], "vector": _unit_vec(384)} for it in items]},
        headers=headers_a,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(client.post, f"/api/ingest/{tx_ids[0]}/commit", json={"email": "alice@example.com"}, headers=headers_a)
        f2 = pool.submit(client.post, f"/api/ingest/{tx_ids[0]}/commit", json={"email": "alice@example.com"}, headers=headers_a)
        codes = sorted([f1.result().status_code, f2.result().status_code])
    assert codes == [200, 409]

    # Expired transaction -> 410
    tx_path = tmp_path / "user_data" / "alice@example.com" / "ingest_tx" / f"{tx_ids[1]}.json"
    tx_data = json.loads(tx_path.read_text())
    tx_data["expires_at"] = time.time() - 5
    tx_path.write_text(json.dumps(tx_data))
    assert client.get(f"/api/ingest/{tx_ids[1]}/status", params={"email": "alice@example.com"}, headers=headers_a).status_code == 410


def test_browser_mode_login_new_and_existing_index(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "browser")
    monkeypatch.setenv("RERANKER_PROVIDER", "browser")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()
    import auth
    auth.auth_servers.clear()
    auth.auth_servers["u1@example.com"] = {
        "tx_id": "tx_u1",
        "state": "s_u1",
        "auth_url": "https://accounts.google.com/o/oauth2/auth?state=s_u1",
        "status": "authenticated",
        "port": None,
        "created_at": time.time(),
        "expires_at": time.time() + 300,
        "real_email": "u1@example.com",
        "error": None,
        "claimed": False,
    }
    monkeypatch.setattr("main.authenticate_drive", lambda uid, run_server=False: object())
    monkeypatch.setattr(api, "get_user_profile", lambda creds: {"email": "u1@example.com", "name": "U1", "sub": "sub1"})

    client = TestClient(api.app)
    r = client.post("/api/login", json={"email": "u1@example.com", "tx_id": "tx_u1"})
    assert r.status_code == 200
    assert r.json()["success"] is True
    assert api.sessions["u1@example.com"]["requires_browser_sync"] is True
