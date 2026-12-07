import time
from fastapi.testclient import TestClient
import api
import auth


def test_single_oauth_transaction_and_polling_preserves_state(monkeypatch):
    monkeypatch.setenv("APP_MODE", "personal")
    auth.auth_servers.clear()

    calls = []

    def fake_run_bg(user_id: str, port: int, login_hint: str = None, ttl_seconds: int = 300):
        calls.append((user_id, port))
        tx = {
            "tx_id": f"tx_{user_id}",
            "state": f"state_{user_id}",
            "auth_url": f"https://accounts.google.com/o/oauth2/auth?state=state_{user_id}",
            "status": "pending",
            "port": port,
            "created_at": time.time(),
            "expires_at": time.time() + ttl_seconds,
            "real_email": None,
            "error": None,
        }
        auth.auth_servers[user_id] = tx
        return tx

    monkeypatch.setattr(api, "run_background_auth_server", fake_run_bg)
    monkeypatch.setattr(api, "get_free_port", lambda: 54321)

    client = TestClient(api.app)

    # First login initiates one transaction
    r1 = client.post("/api/login", json={"email": "alice@example.com"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["requires_auth"] is True
    assert d1["tx_id"] == "tx_alice@example.com"
    assert len(calls) == 1

    # Repeated login reuses existing pending transaction without starting a new server
    r2 = client.post("/api/login", json={"email": "alice@example.com"})
    assert r2.status_code == 200
    assert r2.json()["auth_url"] == d1["auth_url"]
    assert len(calls) == 1

    # Repeated status polling does not regenerate state or auth_url
    for _ in range(3):
        rs = client.get("/api/auth/status", params={"user_id": "alice@example.com", "tx_id": d1["tx_id"]})
        assert rs.status_code == 200
        assert rs.json()["status"] == "pending"
    assert auth.auth_servers["alice@example.com"]["state"] == "state_alice@example.com"

    # Wrong tx_id cannot claim transaction
    r_bad = client.get("/api/auth/status", params={"user_id": "alice@example.com", "tx_id": "wrong_tx"})
    assert r_bad.status_code == 404

    # Expired transaction transitions to expired
    auth.auth_servers["alice@example.com"]["expires_at"] = time.time() - 1
    r_exp = client.get("/api/auth/status", params={"user_id": "alice@example.com", "tx_id": d1["tx_id"]})
    assert r_exp.status_code == 200
    assert r_exp.json()["status"] == "expired"


def test_unauthenticated_email_login_cannot_bypass_oauth(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("ENFORCE_AUTH", "false")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    auth.auth_servers.clear()

    # Pre-create a token file for victim@example.com
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)
    (tokens_dir / "victim@example.com_token.json").write_text('{"token": "fake"}', encoding="utf-8")

    monkeypatch.setattr(
        api,
        "run_background_auth_server",
        lambda uid, port, login_hint=None, ttl_seconds=300: auth.auth_servers.setdefault(
            uid,
            {
                "tx_id": "tx_new",
                "state": "s_new",
                "auth_url": "https://accounts.google.com/o/oauth2/auth?state=s_new",
                "status": "pending",
                "port": port,
                "created_at": time.time(),
                "expires_at": time.time() + 300,
                "real_email": None,
                "error": None,
            },
        ),
    )
    monkeypatch.setattr(api, "get_free_port", lambda: 54322)

    client = TestClient(api.app)
    r = client.post("/api/login", json={"email": "victim@example.com"})
    assert r.status_code == 200
    data = r.json()
    assert data["success"] is False
    assert data["requires_auth"] is True
    assert "session_token" not in data

    # Even with ENFORCE_AUTH=false, personal-mode private endpoints fail closed
    r_conv = client.get("/api/conversations", params={"email": "victim@example.com"})
    assert r_conv.status_code == 401


def test_oauth_transaction_cannot_be_replayed_or_claimed_by_other_user(monkeypatch):
    monkeypatch.setenv("APP_MODE", "personal")
    auth.auth_servers.clear()
    auth.auth_servers["alice@example.com"] = {
        "tx_id": "tx_alice",
        "state": "s1",
        "auth_url": "https://accounts.google.com/o/oauth2/auth?state=s1",
        "status": "authenticated",
        "port": 54323,
        "created_at": time.time(),
        "expires_at": time.time() + 300,
        "real_email": "alice@example.com",
        "error": None,
        "claimed": False,
    }

    client = TestClient(api.app)
    # Wrong user trying to claim Alice's tx_id -> 403
    r_other = client.post("/api/login", json={"email": "bob@example.com", "tx_id": "tx_alice"})
    assert r_other.status_code == 403

    # Mark claimed and attempt replay -> 403
    auth.auth_servers["alice@example.com"]["claimed"] = True
    r_replay = client.post("/api/login", json={"email": "alice@example.com", "tx_id": "tx_alice"})
    assert r_replay.status_code == 403
