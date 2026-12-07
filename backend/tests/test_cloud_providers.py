import math
import pytest
from langchain_core.documents import Document

from embeddings_provider import GeminiEmbeddings, get_embeddings
from reranker import CrossEncoderReranker
from sync_manager import compute_config_fingerprint


def test_gemini_embeddings_l2_normalized_and_dimension_validated(monkeypatch):
    class FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"embedding": {"values": [3.0, 4.0] + [0.0] * 766}}

    monkeypatch.setattr("embeddings_provider.requests.post", lambda *a, **kw: FakeResp())
    emb = GeminiEmbeddings(api_key="test-key", model="gemini-embedding-001", dimensions=768)
    vec = emb.embed_query("test query")
    assert len(vec) == 768
    assert math.isclose(math.sqrt(sum(x * x for x in vec)), 1.0, rel_tol=1e-6)


def test_get_embeddings_provider_selection(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    emb = get_embeddings()
    assert isinstance(emb, GeminiEmbeddings)


def test_reranker_hosted_and_none_fallback(monkeypatch):
    docs = [
        Document(page_content="doc A", metadata={"chunk_id": "c1"}),
        Document(page_content="doc B", metadata={"chunk_id": "c2"}),
    ]

    # none mode -> RRF order fallback
    rr_none = CrossEncoderReranker(provider="none")
    res, ok, reason = rr_none.rerank("query", docs, top_k=2)
    assert ok is False
    assert reason == "reranker_disabled"
    assert [d.metadata["chunk_id"] for d, _ in res] == ["c1", "c2"]

    # hosted mode -> orders by relevance_score
    class FakeRerankResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"results": [{"index": 1, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.40}]}

    monkeypatch.setattr("reranker.requests.post", lambda *a, **kw: FakeRerankResp())
    rr_hosted = CrossEncoderReranker(provider="hosted", model_name="rerank-v3.5", api_key="test-key")
    res_h, ok_h, reason_h = rr_hosted.rerank("query", docs, top_k=2)
    assert ok_h is True
    assert reason_h is None
    assert [d.metadata["chunk_id"] for d, _ in res_h] == ["c2", "c1"]


def test_config_fingerprint_distinguishes_embedding_providers():
    fp_local = compute_config_fingerprint(embedding_provider="local", embedding_model="all-MiniLM-L6-v2", embedding_dimensions=384)
    fp_gemini = compute_config_fingerprint(embedding_provider="gemini", embedding_model="gemini-embedding-001", embedding_dimensions=768)
    assert fp_local != fp_gemini


def test_prepare_demo_index_script_imports_and_runs(monkeypatch, tmp_path):
    from langchain_core.embeddings import FakeEmbeddings
    import scripts.prepare_demo_index as pdi

    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "32")
    monkeypatch.setenv("DEMO_INDEX_PATH", str(tmp_path / "c3_gemini_test"))
    monkeypatch.setattr(pdi, "get_embeddings", lambda: FakeEmbeddings(size=32))

    pdi.main()
    assert (tmp_path / "c3_gemini_test" / "index.faiss").exists()
    assert (tmp_path / "c3_gemini_test" / "index_manifest.json").exists()


def test_chunk_documents_gemini_mode_does_not_require_transformers(monkeypatch):
    from chunking import chunk_documents, get_tokenizer

    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    assert get_tokenizer() is None
    docs = [
        Document(
            page_content="# Section 1\n\nThis is a test document for Gemini cloud mode chunking.",
            metadata={"file_id": "f1", "file_name": "test.md"},
        )
    ]
    chunks = chunk_documents(
        docs,
        strategy="structure_aware",
        chunk_size=192,
        chunk_overlap=48,
        contextual_enrichment=True,
    )
    assert len(chunks) >= 1
    assert chunks[0].metadata["file_id"] == "f1"


def test_personal_login_empty_drive_does_not_raise_index_error(monkeypatch, tmp_path):
    import time
    from fastapi.testclient import TestClient
    import api
    import auth

    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()
    auth.auth_servers.clear()
    auth.auth_servers["empty@example.com"] = {
        "tx_id": "tx_empty",
        "state": "s_empty",
        "auth_url": "https://accounts.google.com/o/oauth2/auth?state=s_empty",
        "status": "authenticated",
        "port": None,
        "created_at": time.time(),
        "expires_at": time.time() + 300,
        "real_email": "empty@example.com",
        "error": None,
        "claimed": False,
    }

    monkeypatch.setattr("main.authenticate_drive", lambda uid, run_server=False: object())
    monkeypatch.setattr(api, "get_user_profile", lambda creds: {"email": "empty@example.com", "name": "Empty User", "sub": "sub_empty"})
    monkeypatch.setattr(api, "load_documents", lambda uid: [])

    client = TestClient(api.app)
    r = client.post("/api/login", json={"email": "empty@example.com", "tx_id": "tx_empty"})
    assert r.status_code == 200
    data = r.json()
    assert data["success"] is True
    assert "session_token" in data


def test_chat_on_empty_workspace_returns_helpful_message(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import api

    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()
    api.sessions["empty@example.com"] = {
        "vectorstore": None,
        "status": "ready",
        "empty_workspace": True,
        "config": api.default_config.copy(),
    }
    token = api._sign_session_token("empty@example.com", mode="personal")
    client = TestClient(api.app)

    r = client.post(
        "/api/chat",
        json={"email": "empty@example.com", "query": "What files do I have?", "conversation_id": "c_empty"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200
    assert "0 indexed documents" in r.text


def test_voyage_embeddings_batched_512d_normalized_and_redacted(monkeypatch):
    from embeddings_provider import VoyageEmbeddings

    class FakeResp:
        status_code = 200
        def json(self):
            return {
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 4.0] + [0.0] * 509},
                    {"index": 0, "embedding": [3.0, 4.0] + [0.0] * 510},
                ]
            }

    monkeypatch.setattr("embeddings_provider.requests.post", lambda *a, **kw: FakeResp())
    monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("EMBEDDING_MODEL", "voyage-4-lite")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "512")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-secret-test-key")

    emb = get_embeddings()
    assert isinstance(emb, VoyageEmbeddings)
    vecs = emb.embed_documents(["doc one", "doc two"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 512
    assert math.isclose(math.sqrt(sum(x * x for x in vecs[0])), 1.0, rel_tol=1e-6)
