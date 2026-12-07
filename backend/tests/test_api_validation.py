from fastapi.testclient import TestClient
import api


client = TestClient(api.app)


def test_chat_rejects_empty_query():
    token = api._sign_session_token("user@example.com", mode="personal")
    res = client.post(
        "/api/chat",
        json={"email": "user@example.com", "query": "   ", "conversation_id": "conv1"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_chat_rejects_path_traversal_user_id():
    res = client.post("/api/chat", json={"email": "../other_user", "query": "hello", "conversation_id": "conv1"})
    assert res.status_code == 400
    assert "invalid" in res.json()["detail"].lower()


def test_conversations_rejects_path_traversal():
    res = client.get("/api/conversations?email=../../etc")
    assert res.status_code == 400
