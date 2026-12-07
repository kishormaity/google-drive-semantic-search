from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
import api
from retrieval_pipeline import _get_cached_bm25

client = TestClient(api.app)


def test_bm25_cache_invalidates_on_same_count_modification(fake_embeddings):
    d1 = Document(page_content="Doc 1", metadata={"file_id": "d1", "chunk_id": "c1_v1"})
    d1_mod = Document(page_content="Doc 1 modified", metadata={"file_id": "d1", "chunk_id": "c1_v2"})
    vs = FAISS.from_documents([d1], fake_embeddings)
    b1 = _get_cached_bm25(vs, [d1])
    b2 = _get_cached_bm25(vs, [d1_mod])
    assert b1 is not b2


def test_conversation_get_delete_patch_enforce_auth(monkeypatch):
    monkeypatch.setenv("ENFORCE_AUTH", "true")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    token_alice = api._sign_session_token("alice@example.com")

    for method, url, kwargs in [
        ("get", "/api/conversation/c1?email=bob@example.com", {}),
        ("delete", "/api/conversation/c1?email=bob@example.com", {}),
        ("patch", "/api/conversation/c1?email=bob@example.com", {"json": {"title": "New"}}),
    ]:
        res = getattr(client, method)(url, headers={"Authorization": f"Bearer {token_alice}"}, **kwargs)
        assert res.status_code == 403
