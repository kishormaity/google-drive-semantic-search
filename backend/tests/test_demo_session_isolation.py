from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import api

client = TestClient(api.app)


def test_two_demo_sessions_are_isolated(monkeypatch):
    monkeypatch.setenv("APP_MODE", "demo")
    monkeypatch.setenv("ENFORCE_AUTH", "true")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")

    with patch("api.get_user_vectorstore", return_value=MagicMock()):
        res_a = client.post("/api/login", json={"email": ""})
        res_b = client.post("/api/login", json={"email": ""})

    assert res_a.status_code == 200 and res_b.status_code == 200
    a, b = res_a.json(), res_b.json()
    assert a["email"].startswith("demo_")
    assert b["email"].startswith("demo_")
    assert a["email"] != b["email"]

    # Both start with empty conversation histories
    list_a = client.get(f"/api/conversations?email={a['email']}", headers={"Authorization": f"Bearer {a['session_token']}"})
    list_b = client.get(f"/api/conversations?email={b['email']}", headers={"Authorization": f"Bearer {b['session_token']}"})
    assert list_a.status_code == 200 and list_a.json() == []
    assert list_b.status_code == 200 and list_b.json() == []

    # Session B cannot access Session A's conversations
    cross = client.get(f"/api/conversations?email={a['email']}", headers={"Authorization": f"Bearer {b['session_token']}"})
    assert cross.status_code == 403
