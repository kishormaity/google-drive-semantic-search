import os
import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import FakeEmbeddings

import api
from retrieval_pipeline import run_retrieval_pipeline, _get_cached_bm25, invalidate_bm25_cache


def _build_user_faiss(marker: str, filename: str, file_id: str) -> FAISS:
    emb = FakeEmbeddings(size=32)
    doc = Document(
        page_content=f"Confidential document {filename}. Secret marker: {marker}.",
        metadata={
            "file_id": file_id,
            "file_name": filename,
            "chunk_id": f"{file_id}_0",
            "content_sha256": f"sha_{marker}",
            "source_url": f"https://drive.google.com/file/d/{file_id}/view",
        },
    )
    return FAISS.from_documents([doc], emb)


def test_multi_tenant_retrieval_and_bm25_isolation():
    invalidate_bm25_cache()
    vs_a = _build_user_faiss("ALPHA_PRIVATE_92741", "alpha_private.txt", "file_a1")
    vs_b = _build_user_faiss("BETA_PRIVATE_58392", "beta_private.txt", "file_b1")

    for mode in ("dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank"):
        docs_a, _ = run_retrieval_pipeline(vs_a, "ALPHA_PRIVATE_92741", mode=mode, final_k=4)
        text_a = "\n".join(d.page_content for d in docs_a)
        assert "ALPHA_PRIVATE_92741" in text_a
        assert "BETA_PRIVATE_58392" not in text_a

        docs_b, _ = run_retrieval_pipeline(vs_b, "BETA_PRIVATE_58392", mode=mode, final_k=4)
        text_b = "\n".join(d.page_content for d in docs_b)
        assert "BETA_PRIVATE_58392" in text_b
        assert "ALPHA_PRIVATE_92741" not in text_b

    # Metadata filter cannot bypass tenant boundary
    docs_a_filtered, _ = run_retrieval_pipeline(
        vs_a, "BETA_PRIVATE_58392", mode="hybrid_rrf", filters={"file_name": "beta_private.txt"}, final_k=4
    )
    assert all("BETA_PRIVATE_58392" not in d.page_content for d in docs_a_filtered)


def test_bm25_cache_same_count_modification_and_tenant_isolation():
    invalidate_bm25_cache()
    vs_a1 = _build_user_faiss("ALPHA_PRIVATE_92741", "alpha_private.txt", "file_a1")
    vs_a2 = _build_user_faiss("ALPHA_UPDATED_11111", "alpha_private.txt", "file_a1")
    vs_b = _build_user_faiss("BETA_PRIVATE_58392", "beta_private.txt", "file_b1")

    docs_a1 = list(vs_a1.docstore._dict.values())
    docs_a2 = list(vs_a2.docstore._dict.values())
    docs_b = list(vs_b.docstore._dict.values())

    bm25_a1 = _get_cached_bm25(vs_a1, docs_a1, tenant_id="alpha@example.com")
    bm25_a2 = _get_cached_bm25(vs_a2, docs_a2, tenant_id="alpha@example.com")
    bm25_b = _get_cached_bm25(vs_b, docs_b, tenant_id="beta@example.com")

    assert bm25_a1 is not bm25_a2
    assert bm25_a1 is not bm25_b
    res_a2 = bm25_a2.retrieve("ALPHA_UPDATED_11111", top_k=2)
    assert any("ALPHA_UPDATED_11111" in d.page_content for d, _ in res_a2)
    assert all("BETA_PRIVATE_58392" not in d.page_content for d, _ in res_a2)


def test_concurrent_multi_tenant_retrieval():
    vs_a = _build_user_faiss("ALPHA_PRIVATE_92741", "alpha_private.txt", "file_a1")
    vs_b = _build_user_faiss("BETA_PRIVATE_58392", "beta_private.txt", "file_b1")

    def _query(vs, q, expected, forbidden):
        docs, _ = run_retrieval_pipeline(vs, q, mode="hybrid_rrf", final_k=2)
        joined = "\n".join(d.page_content for d in docs)
        assert expected in joined
        assert forbidden not in joined

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        for _ in range(5):
            futures.append(pool.submit(_query, vs_a, "ALPHA_PRIVATE_92741", "ALPHA_PRIVATE_92741", "BETA_PRIVATE_58392"))
            futures.append(pool.submit(_query, vs_b, "BETA_PRIVATE_58392", "BETA_PRIVATE_58392", "ALPHA_PRIVATE_92741"))
        for f in futures:
            f.result()


def test_endpoint_authorization_and_token_binding(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("ENFORCE_AUTH", "true")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    token_a = api._sign_session_token("alpha@example.com", mode="personal")
    token_demo = api._sign_session_token("demo_123456", mode="demo")
    expired_token = api._sign_session_token("alpha@example.com", mode="personal", ttl_seconds=-10)

    client = TestClient(api.app)

    # Missing token -> 401
    r = client.get("/api/conversations", params={"email": "alpha@example.com"})
    assert r.status_code == 401

    # Forged user_id with User A's token -> 403
    r = client.get(
        "/api/conversations",
        params={"email": "beta@example.com"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r.status_code == 403

    # Demo token in personal mode -> 403
    r = client.get(
        "/api/conversations",
        params={"email": "demo_123456"},
        headers={"Authorization": f"Bearer {token_demo}"},
    )
    assert r.status_code == 403

    # Expired token -> 401
    r = client.get(
        "/api/conversations",
        params={"email": "alpha@example.com"},
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert r.status_code == 401

    # Path traversal -> 400
    r = client.get(
        "/api/conversations",
        params={"email": "../etc/passwd"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r.status_code == 400

    # Empty personal index does not fall back to demo -> 400
    r = client.post(
        "/api/chat",
        json={"email": "alpha@example.com", "query": "hello", "conversation_id": "conv1"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r.status_code == 400

    # Sync without auth -> 401
    r = client.post("/api/sync", json={"email": "alpha@example.com"})
    assert r.status_code == 401


def test_sync_user_a_does_not_modify_user_b_index(tmp_path):
    from sync_manager import reconcile_and_sync

    emb = FakeEmbeddings(size=32)
    idx_a = str(tmp_path / "user_data" / "alpha@example.com" / "faiss_index")
    idx_b = str(tmp_path / "user_data" / "beta@example.com" / "faiss_index")

    files_a = [{"id": "fa1", "name": "alpha_private.txt", "mimeType": "text/plain", "modifiedTime": "2026-12-01T00:00:00Z"}]
    files_b = [{"id": "fb1", "name": "beta_private.txt", "mimeType": "text/plain", "modifiedTime": "2026-12-01T00:00:00Z"}]

    vs_a, _ = reconcile_and_sync(files_a, lambda f: "ALPHA_PRIVATE_92741", idx_a, emb)
    vs_b, _ = reconcile_and_sync(files_b, lambda f: "BETA_PRIVATE_58392", idx_b, emb)

    # Now sync User A with new content
    files_a_v2 = [{"id": "fa1", "name": "alpha_private.txt", "mimeType": "text/plain", "modifiedTime": "2026-12-02T00:00:00Z"}]
    vs_a2, _ = reconcile_and_sync(files_a_v2, lambda f: "ALPHA_SYNCED_77777", idx_a, emb)

    docs_a2 = list(vs_a2.docstore._dict.values())
    docs_b = list(vs_b.docstore._dict.values())
    assert any("ALPHA_SYNCED_77777" in d.page_content for d in docs_a2)
    assert all("BETA_PRIVATE_58392" not in d.page_content for d in docs_a2)
    assert any("BETA_PRIVATE_58392" in d.page_content for d in docs_b)
    assert all("ALPHA_SYNCED_77777" not in d.page_content for d in docs_b)


def test_personal_mode_fails_closed_when_enforce_auth_unset(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.delenv("ENFORCE_AUTH", raising=False)
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))

    client = TestClient(api.app)
    r = client.get("/api/conversations", params={"email": "alpha@example.com"})
    assert r.status_code == 401


def test_demo_session_cannot_access_private_index_or_sync(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "demo")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key")
    api.sessions.clear()

    # Pre-populate a private index on disk that demo must never see
    priv_dir = tmp_path / "user_data" / "alpha@example.com" / "faiss_index"
    priv_dir.mkdir(parents=True, exist_ok=True)

    client = TestClient(api.app)
    r = client.post("/api/sync", json={"email": "alpha@example.com"})
    assert r.status_code == 403


def test_authenticated_streaming_chat_returns_200_and_sse_tokens(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    vs_a = _build_user_faiss("ALPHA_PRIVATE_92741", "alpha_private.txt", "file_a1")
    api.sessions["alpha@example.com"] = {"vectorstore": vs_a, "status": "ready", "config": api.default_config.copy()}

    # Mock query_llm_stream to emit deterministic SSE-compatible chunks
    def fake_stream(vectorstore, query, conversation_history=None, config=None, user_id=None):
        yield "ALPHA_PRIVATE_92741 "
        yield "verified."

    monkeypatch.setattr(api, "query_llm_stream", fake_stream)
    token_a = api._sign_session_token("alpha@example.com", mode="personal")

    client = TestClient(api.app)

    # Unauthenticated -> 401
    r_unauth = client.post("/api/chat", json={"email": "alpha@example.com", "query": "What is my secret?", "conversation_id": "c1"})
    assert r_unauth.status_code == 401

    # Authenticated -> 200 + SSE token events
    r_auth = client.post(
        "/api/chat",
        json={"email": "alpha@example.com", "query": "What is my secret?", "conversation_id": "c1"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r_auth.status_code == 200
    assert "ALPHA_PRIVATE_92741" in r_auth.text


def test_document_inventory_and_exact_filename_lookup_isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    emb = FakeEmbeddings(size=32)
    docs = [
        Document(page_content="chunk 1", metadata={"file_id": "fa1", "file_name": "NeuroRoute_SNH_AI_Track.pdf", "file_type": "application/pdf", "folder": "root", "modified_time": "2026-12-01T00:00:00Z", "source_url": "https://drive.google.com/file/d/fa1/view"}),
        Document(page_content="chunk 2", metadata={"file_id": "fa1", "file_name": "NeuroRoute_SNH_AI_Track.pdf", "file_type": "application/pdf", "folder": "root", "modified_time": "2026-12-01T00:00:00Z", "source_url": "https://drive.google.com/file/d/fa1/view"}),
    ]
    api.sessions["alpha@example.com"] = {"vectorstore": FAISS.from_documents(docs, emb), "status": "ready", "config": api.default_config.copy()}
    token_a = api._sign_session_token("alpha@example.com", mode="personal")
    client = TestClient(api.app)

    r_inv = client.post(
        "/api/chat",
        json={"email": "alpha@example.com", "query": "What documents are available in my Google Drive?", "conversation_id": "c_inv"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r_inv.status_code == 200
    assert "1 document" in r_inv.text
    assert "NeuroRoute_SNH_AI_Track.pdf" in r_inv.text

    r_find = client.post(
        "/api/chat",
        json={"email": "alpha@example.com", "query": "Find NeuroRoute_SNH_AI_Track.pdf", "conversation_id": "c_find"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r_find.status_code == 200
    assert "https://drive.google.com/file/d/fa1/view" in r_find.text


def test_document_count_and_pdf_inventory_vs_content_rag(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    emb = FakeEmbeddings(size=32)
    # 13 chunks from 1 PDF (same file_id) + 1 PDF with identical filename but different file_id
    docs = [
        Document(page_content=f"chunk {i}", metadata={"file_id": "fa1", "file_name": "NeuroRoute_SNH_AI_Track.pdf", "file_type": "application/pdf", "folder": "root", "source_url": "https://drive.google.com/file/d/fa1/view"})
        for i in range(13)
    ] + [
        Document(page_content="second file", metadata={"file_id": "fa2", "file_name": "NeuroRoute_SNH_AI_Track.pdf", "file_type": "application/pdf", "folder": "archive", "source_url": "https://drive.google.com/file/d/fa2/view"})
    ]
    api.sessions["alpha@example.com"] = {"vectorstore": FAISS.from_documents(docs, emb), "status": "ready", "config": api.default_config.copy()}
    token_a = api._sign_session_token("alpha@example.com", mode="personal")
    client = TestClient(api.app)

    # Workspace count -> 2 unique documents (by file_id), bypassing LLM
    r_cnt = client.post(
        "/api/chat",
        json={"email": "alpha@example.com", "query": "How many documents are indexed?", "conversation_id": "c_cnt"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r_cnt.status_code == 200
    assert "2 documents" in r_cnt.text

    # Content-level question about NeuroRoute's synthetic corpus -> routes to normal RAG (query_llm_native_stream)
    rag_called = []
    import query_engine
    monkeypatch.setattr(query_engine, "query_llm_native_stream", lambda **kw: (rag_called.append(True), iter([{"event": "token", "text": "14 synthetic docs"}, {"event": "done"}]))[1])

    r_rag = client.post(
        "/api/chat",
        json={"email": "alpha@example.com", "query": "How many documents are in NeuroRoute's synthetic corpus?", "conversation_id": "c_rag"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert r_rag.status_code == 200
    assert rag_called == [True]
    assert "14 synthetic docs" in r_rag.text
