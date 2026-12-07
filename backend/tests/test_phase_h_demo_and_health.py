from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
import api
from retrieval_pipeline import _get_cached_bm25

client = TestClient(api.app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_demo_mode_blocks_drive_sync(monkeypatch):
    monkeypatch.setenv("APP_MODE", "demo")
    res = client.post("/api/sync", json={"email": "demo@example.com"})
    assert res.status_code == 403
    assert "demo mode" in res.json()["detail"].lower()


def test_demo_mode_login_skips_oauth(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "demo")
    # Ensure demo index exists or mock get_user_vectorstore
    from unittest.mock import MagicMock, patch
    with patch("api.get_user_vectorstore", return_value=MagicMock()):
        res = client.post("/api/login", json={"email": ""})
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["email"].startswith("demo_")
    assert data.get("requires_auth") is not True
    assert "auth_url" not in data


def test_bm25_cache_invalidates_on_doc_count_change(fake_embeddings):
    d1 = Document(page_content="Doc 1", metadata={"file_id": "d1", "chunk_id": "c1"})
    d2 = Document(page_content="Doc 2", metadata={"file_id": "d2", "chunk_id": "c2"})
    vs = FAISS.from_documents([d1], fake_embeddings)
    b1 = _get_cached_bm25(vs, [d1])
    b2 = _get_cached_bm25(vs, [d1, d2])
    assert b1 is not b2
