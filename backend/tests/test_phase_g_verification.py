from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
import api
from retrieval_pipeline import _get_cached_bm25
from sparse_retriever import BM25Retriever

client = TestClient(api.app)


def test_bm25_small_corpus_one_and_two_docs():
    d1 = Document(page_content="Experiment RAG-EXP-004 uses RRF.", metadata={"file_id": "d1", "chunk_id": "c1"})
    d2 = Document(page_content="Security prompt injection.", metadata={"file_id": "d2", "chunk_id": "c2"})

    r1 = BM25Retriever([d1]).retrieve("RAG-EXP-004", top_k=2)
    assert len(r1) == 1 and r1[0][0].metadata["file_id"] == "d1"

    r2 = BM25Retriever([d1, d2]).retrieve("RAG-EXP-004", top_k=2)
    assert len(r2) == 1 and r2[0][0].metadata["file_id"] == "d1"


def test_hmac_session_authorization_blocks_cross_user_access(monkeypatch):
    monkeypatch.setenv("ENFORCE_AUTH", "true")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    token_alice = api._sign_session_token("alice@example.com")

    # Missing token -> 401
    res_no_auth = client.get("/api/conversations?email=alice@example.com")
    assert res_no_auth.status_code == 401

    # Alice's token accessing Bob's data -> 403
    res_cross = client.get(
        "/api/conversations?email=bob@example.com",
        headers={"Authorization": f"Bearer {token_alice}"},
    )
    assert res_cross.status_code == 403

    # Alice's token accessing Alice's data -> 200
    res_ok = client.get(
        "/api/conversations?email=alice@example.com",
        headers={"Authorization": f"Bearer {token_alice}"},
    )
    assert res_ok.status_code == 200


def test_bm25_cache_reuses_instance(fake_embeddings):
    docs = [Document(page_content="Alpha", metadata={"file_id": "d1", "chunk_id": "c1"})]
    vs = FAISS.from_documents(docs, fake_embeddings)
    b1 = _get_cached_bm25(vs, docs)
    b2 = _get_cached_bm25(vs, docs)
    assert b1 is b2
