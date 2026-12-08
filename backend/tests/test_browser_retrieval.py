from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import FakeEmbeddings

import api
import ingest_manager as im
import retrieval_tx_manager as rtm


def _unit_vec(dims: int = 384) -> list:
    v = [0.0] * dims
    v[0] = 0.6
    v[1] = 0.8
    return v


def test_browser_retrieval_prepare_retrieve_generate_e2e(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    emb = FakeEmbeddings(size=384)
    docs = [
        Document(page_content="NeuroRoute routes LLMs.", metadata={"file_id": "f1", "file_name": "nr.md", "chunk_id": "c1", "source_url": "https://drive.google.com/file/d/f1/view"}),
        Document(page_content="The weather is sunny.", metadata={"file_id": "f2", "file_name": "w.md", "chunk_id": "c2", "source_url": "https://drive.google.com/file/d/f2/view"}),
    ]
    api.sessions["alice@example.com"] = {"vectorstore": FAISS.from_documents(docs, emb), "status": "ready", "config": api.default_config.copy()}
    token_a = api._sign_session_token("alice@example.com", mode="personal")
    headers_a = {"Authorization": f"Bearer {token_a}"}
    client = TestClient(api.app)

    # 1. Prepare
    r_prep = client.post("/api/chat/prepare", json={"email": "alice@example.com", "query": "What is NeuroRoute?", "conversation_id": "conv1"}, headers=headers_a)
    assert r_prep.status_code == 200
    d_prep = r_prep.json()
    tx_id = d_prep["transaction_id"]
    assert d_prep["expected_embedding_fingerprint"] == im.BROWSER_EMBEDDING_FINGERPRINT

    # 2. Retrieve
    r_ret = client.post(
        "/api/chat/retrieve",
        json={"email": "alice@example.com", "transaction_id": tx_id, "query_vector": _unit_vec(384), "embedding_fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT},
        headers=headers_a,
    )
    assert r_ret.status_code == 200
    cands = r_ret.json()["candidates"]
    assert len(cands) >= 1

    # 3. Generate (with mocked Groq)
    monkeypatch.setattr("query_engine.query_llm_groq", lambda prompt, temperature=0.1: iter(["NeuroRoute ", "routes LLMs [1]."]))
    scores = [{"chunk_id": c["chunk_id"], "score": 9.0 if c["chunk_id"] == "c1" else -5.0} for c in cands]
    r_gen = client.post(
        "/api/chat/generate",
        json={"email": "alice@example.com", "transaction_id": tx_id, "reranker_fingerprint": rtm.BROWSER_RERANKER_FINGERPRINT, "scores": scores},
        headers=headers_a,
    )
    assert r_gen.status_code == 200
    assert '"delta": "NeuroRoute "' in r_gen.text
    assert '"delta": "routes LLMs [1]."' in r_gen.text

    # Replay generate -> 409
    r_replay = client.post(
        "/api/chat/generate",
        json={"email": "alice@example.com", "transaction_id": tx_id, "reranker_fingerprint": rtm.BROWSER_RERANKER_FINGERPRINT, "scores": scores},
        headers=headers_a,
    )
    assert r_replay.status_code == 409


def test_browser_retrieval_security_checks(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_MODE", "personal")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    api.sessions.clear()

    emb = FakeEmbeddings(size=384)
    docs = [Document(page_content="NeuroRoute.", metadata={"file_id": "f1", "file_name": "nr.md", "chunk_id": "c1"})]
    api.sessions["alice@example.com"] = {"vectorstore": FAISS.from_documents(docs, emb), "status": "ready", "config": api.default_config.copy()}
    token_a = api._sign_session_token("alice@example.com", mode="personal")
    token_b = api._sign_session_token("bob@example.com", mode="personal")
    client = TestClient(api.app)

    assert client.post("/api/chat/prepare", json={"email": "alice@example.com", "query": "hi", "conversation_id": "c1"}).status_code == 401
    tx_id = client.post("/api/chat/prepare", json={"email": "alice@example.com", "query": "Compare NeuroRoute and FAISS", "conversation_id": "c1"}, headers={"Authorization": f"Bearer {token_a}"}).json()["transaction_id"]

    # Cross-user retrieve -> 400/403/404
    assert client.post("/api/chat/retrieve", json={"email": "bob@example.com", "transaction_id": tx_id}, headers={"Authorization": f"Bearer {token_b}"}).status_code in (400, 403, 404)

    # Wrong fingerprint -> 400
    assert client.post("/api/chat/retrieve", json={"email": "alice@example.com", "transaction_id": tx_id, "query_vector": _unit_vec(384), "embedding_fingerprint": "bad"}, headers={"Authorization": f"Bearer {token_a}"}).status_code == 400

    # Valid retrieve
    cands = client.post("/api/chat/retrieve", json={"email": "alice@example.com", "transaction_id": tx_id, "query_vector": _unit_vec(384), "embedding_fingerprint": im.BROWSER_EMBEDDING_FINGERPRINT}, headers={"Authorization": f"Bearer {token_a}"}).json()["candidates"]

    # Unauthorized chunk_id -> 400
    assert client.post(
        "/api/chat/generate",
        json={"email": "alice@example.com", "transaction_id": tx_id, "reranker_fingerprint": rtm.BROWSER_RERANKER_FINGERPRINT, "scores": [{"chunk_id": "evil_id", "score": 1.0}]},
        headers={"Authorization": f"Bearer {token_a}"},
    ).status_code == 400



def test_followup_queries_and_conversation_turns(tmp_path, monkeypatch):
    """Verify multi-turn prepare/retrieve/generate, rewriting, citations history, and error handling."""
    import sys
    import json
    from fastapi.testclient import TestClient
    import api
    import retrieval_tx_manager as rtx

    from langchain_core.documents import Document

    class _FakeVectorStore:
        class _Docstore:
            _dict = {"0": Document(page_content="NeuroRoute uses LangGraph for adaptive routing.", metadata={"file_id": "f1", "file_name": "neuroroute.md", "chunk_id": "c1", "source_url": "https://drive.google.com/file/d/f1/view"})}
        docstore = _Docstore()
        def similarity_search_by_vector(self, vec, k=5):
            return [self.docstore._dict["0"]]

    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    monkeypatch.setattr(api, "get_user_vectorstore", lambda uid: _FakeVectorStore())
    monkeypatch.setattr(api, "verify_session_access", lambda email, auth=None: "user_a")
    monkeypatch.setattr("query_engine.query_llm_groq", lambda prompt, temperature=0.2: iter(["Answer ", "text."]))

    client = TestClient(api.app)
    conv_id = "conv_followup_1"

    # 1. First question in a new conversation (empty history)
    r1 = client.post("/api/chat/prepare", json={
        "email": "a@example.com",
        "conversation_id": conv_id,
        "query": "What technical skills and project experience are mentioned in my resume?",
    })
    assert r1.status_code == 200
    tx1 = r1.json()["transaction_id"]

    # Retrieve & generate turn 1
    import math
    unit_vec = [0.1 / math.sqrt(384 * 0.01)] * 384
    ret1 = client.post("/api/chat/retrieve", json={
        "email": "a@example.com",
        "transaction_id": tx1,
        "query_vector": unit_vec,
        "embedding_fingerprint": rtx.BROWSER_EMBEDDING_FINGERPRINT,
    })
    assert ret1.status_code == 200
    cands1 = ret1.json()["candidates"]
    gen1 = client.post("/api/chat/generate", json={
        "email": "a@example.com",
        "transaction_id": tx1,
        "reranker_fingerprint": rtx.BROWSER_RERANKER_FINGERPRINT,
        "scores": [{"chunk_id": c["chunk_id"], "score": 0.9} for c in cands1],
    })
    assert gen1.status_code == 200

    # 2. Second question (explicitly self-contained follow-up) with citations/metadata in history
    r2 = client.post("/api/chat/prepare", json={
        "email": "a@example.com",
        "conversation_id": conv_id,
        "query": "Why does NeuroRoute use LangGraph, and how does its adaptive routing mechanism work?",
    })
    assert r2.status_code == 200
    assert isinstance(r2.json().get("rewritten_query"), str)

    # 3. Follow-up requiring conversational context (pronoun-based)
    r3 = client.post("/api/chat/prepare", json={
        "email": "a@example.com",
        "conversation_id": conv_id,
        "query": "How does its adaptive routing work?",
    })
    assert r3.status_code == 200
    assert isinstance(r3.json().get("rewritten_query"), str)

    # 4. Query rewriting failure handling falls back to original query
    monkeypatch.setattr("query_transformer.rewrite_conversational_query", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    r4 = client.post("/api/chat/prepare", json={
        "email": "a@example.com",
        "conversation_id": conv_id,
        "query": "Tell me more about it",
    })
    assert r4.status_code == 200
    assert r4.json().get("rewritten_query") == "Tell me more about it"

    # 5. Browser mode without server-side fastembed loading
    assert "fastembed" not in sys.modules



def test_inventory_query_and_sse_delta_optimization(tmp_path, monkeypatch):
    """Verify deterministic inventory counting by file_id, empty index handling, and SSE delta payload reduction."""
    from fastapi.testclient import TestClient
    import api
    import retrieval_tx_manager as rtx
    from langchain_core.documents import Document

    class _MultiChunkVS:
        class _Docstore:
            _dict = {
                "0": Document(page_content="Chunk 1 of resume", metadata={"file_id": "f1", "file_name": "resume.pdf", "file_type": "application/pdf", "chunk_id": "c1", "source_url": "https://drive.google.com/file/d/f1/view"}),
                "1": Document(page_content="Chunk 2 of resume", metadata={"file_id": "f1", "file_name": "resume.pdf", "file_type": "application/pdf", "chunk_id": "c2", "source_url": "https://drive.google.com/file/d/f1/view"}),
                "2": Document(page_content="Notes", metadata={"file_id": "f2", "file_name": "notes.md", "file_type": "text/markdown", "chunk_id": "c3", "source_url": "https://drive.google.com/file/d/f2/view"}),
            }
        docstore = _Docstore()
        def similarity_search_by_vector(self, vec, k=5):
            return [self.docstore._dict["0"]]

    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    monkeypatch.setattr(api, "get_user_vectorstore", lambda uid: _MultiChunkVS())
    monkeypatch.setattr(api, "verify_session_access", lambda email, auth=None: "user_a")

    llm_called = []
    monkeypatch.setattr("query_engine.query_llm_groq", lambda *a, **kw: (llm_called.append(True), iter(["ok"]))[1])

    client = TestClient(api.app)
    prep = client.post("/api/chat/prepare", json={"email": "a@example.com", "conversation_id": "c_inv", "query": "list my indexed documents"})
    assert prep.status_code == 200
    tx_id = prep.json()["transaction_id"]

    import math
    unit_vec = [0.1 / math.sqrt(384 * 0.01)] * 384
    ret1 = client.post("/api/chat/retrieve", json={"email": "a@example.com", "transaction_id": tx_id, "query_vector": unit_vec, "embedding_fingerprint": rtx.BROWSER_EMBEDDING_FINGERPRINT})
    assert ret1.status_code == 200
    cands1 = ret1.json()["candidates"]
    gen = client.post("/api/chat/generate", json={"email": "a@example.com", "transaction_id": tx_id, "reranker_fingerprint": rtx.BROWSER_RERANKER_FINGERPRINT, "scores": [{"chunk_id": c["chunk_id"], "score": 0.9} for c in cands1]})
    assert gen.status_code == 200
    assert not llm_called  # Inventory query must not invoke LLM
    assert "2 documents" in gen.text  # 3 chunks -> 2 unique file_ids

    # Measure SSE delta payload vs cumulative payload for 200 chunks
    chunks = ["word " for _ in range(200)]
    monkeypatch.setattr("query_engine.query_llm_groq", lambda *a, **kw: iter(chunks))
    prep2 = client.post("/api/chat/prepare", json={"email": "a@example.com", "conversation_id": "c_sse", "query": "Explain NeuroRoute"})
    tx2 = prep2.json()["transaction_id"]
    import math
    unit_vec = [0.1 / math.sqrt(384 * 0.01)] * 384
    ret2 = client.post("/api/chat/retrieve", json={"email": "a@example.com", "transaction_id": tx2, "query_vector": unit_vec, "embedding_fingerprint": rtx.BROWSER_EMBEDDING_FINGERPRINT})
    cands = ret2.json()["candidates"]
    gen2 = client.post("/api/chat/generate", json={"email": "a@example.com", "transaction_id": tx2, "reranker_fingerprint": rtx.BROWSER_RERANKER_FINGERPRINT, "scores": [{"chunk_id": c["chunk_id"], "score": 0.9} for c in cands]})
    assert gen2.status_code == 200
    assert '"delta":' in gen2.text
    delta_bytes = len(gen2.text.encode("utf-8"))
    cumulative_bytes = sum(len(f'data: {{"text": "{"".join(chunks[:i+1])}"}}\n\n'.encode("utf-8")) for i in range(len(chunks)))
    assert delta_bytes < cumulative_bytes * 0.2



def test_document_specific_filtering_resume_vs_neuroroute(tmp_path, monkeypatch):
    """Verify document-specific queries ('my resume') filter out unrelated docs and abstain when missing."""
    import math
    from fastapi.testclient import TestClient
    import api
    import retrieval_tx_manager as rtx
    from langchain_core.documents import Document

    resume_doc = Document(
        page_content="Skills: Python, FastAPI, LangGraph. Experience: Built IntelliDocs.",
        metadata={"file_id": "f_res", "file_name": "kishor_resume.pdf", "chunk_id": "c_res", "source_url": "https://drive.google.com/file/d/f_res/view"},
    )
    nr_doc = Document(
        page_content="NeuroRoute uses LangGraph for adaptive routing.",
        metadata={"file_id": "f_nr", "file_name": "neuroroute.md", "chunk_id": "c_nr", "source_url": "https://drive.google.com/file/d/f_nr/view"},
    )

    class _MixedVS:
        def __init__(self, docs):
            self.docstore = type("DS", (), {"_dict": {str(i): d for i, d in enumerate(docs)}})()
        def similarity_search_by_vector(self, vec, k=5):
            # Return neuroroute first to simulate higher semantic score
            return list(reversed(list(self.docstore._dict.values())))

    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    monkeypatch.setattr(api, "verify_session_access", lambda email, auth=None: "user_a")
    client = TestClient(api.app)
    unit_vec = [0.1 / math.sqrt(384 * 0.01)] * 384

    # Case 1: Both resume and neuroroute indexed -> only resume chunk returned
    monkeypatch.setattr(api, "get_user_vectorstore", lambda uid: _MixedVS([resume_doc, nr_doc]))
    p1 = client.post("/api/chat/prepare", json={"email": "a@example.com", "conversation_id": "c_doc1", "query": "What technical skills and project experience are mentioned in my resume?"})
    assert p1.status_code == 200
    r1 = client.post("/api/chat/retrieve", json={"email": "a@example.com", "transaction_id": p1.json()["transaction_id"], "query_vector": unit_vec, "embedding_fingerprint": rtx.BROWSER_EMBEDDING_FINGERPRINT})
    assert r1.status_code == 200
    cands1 = r1.json()["candidates"]
    assert len(cands1) == 1
    assert cands1[0]["chunk_id"] == "c_res"

    # Case 2: Only neuroroute indexed (no resume) -> empty candidates (abstain)
    monkeypatch.setattr(api, "get_user_vectorstore", lambda uid: _MixedVS([nr_doc]))
    p2 = client.post("/api/chat/prepare", json={"email": "a@example.com", "conversation_id": "c_doc2", "query": "What technical skills and project experience are mentioned in my resume?"})
    assert p2.status_code == 200
    r2 = client.post("/api/chat/retrieve", json={"email": "a@example.com", "transaction_id": p2.json()["transaction_id"], "query_vector": unit_vec, "embedding_fingerprint": rtx.BROWSER_EMBEDDING_FINGERPRINT})
    assert r2.status_code == 200
    assert r2.json()["candidates"] == []



def test_inventory_query_patterns_and_exclusions():
    """Verify all inventory query variations match _is_inventory_query while content-count questions do not."""
    import api

    inventory_queries = [
        "How many documents are there in my drive?",
        "How many files do I have?",
        "What documents are available in my drive?",
        "List all my indexed documents.",
        "What is the total number of indexed documents?",
        "How many PDFs are available?",
    ]
    for q in inventory_queries:
        assert api._is_inventory_query(q) is True, f"Expected inventory match for: {q}"

    content_queries = [
        "How many documents were used in NeuroRoute's evaluation?",
        "How many documents are in the synthetic evaluation corpus?",
    ]
    for q in content_queries:
        assert api._is_inventory_query(q) is False, f"Expected non-inventory for: {q}"

    sample_inv = [{"file_id": "f1", "file_name": "a.pdf", "file_type": "application/pdf", "folder": "root", "source_url": ""}]
    assert api._format_inventory_response("How many documents are there in my drive?", sample_inv) == "1"
    assert "| Filename |" in api._format_inventory_response("List all my indexed documents.", sample_inv)



def test_generalized_greeting_and_inventory_routing(tmp_path, monkeypatch):
    """Verify generalized greeting/inventory detection, content exclusions, and deterministic execution."""
    import api
    from fastapi.testclient import TestClient
    from langchain_core.documents import Document

    greetings = ["hi", "Hello!", "HEY", "good morning", "good evening.", "Thanks!", "thank you", "goodbye"]
    for g in greetings:
        assert api._is_greeting_query(g) is True, f"Expected greeting for: {g}"
        assert api._is_inventory_query(g) is False

    assert api._is_greeting_query("Hi, explain NeuroRoute's architecture") is False

    inv_queries = [
        "how many documents are in drive",
        "how many documents are there in my drive",
        "how many files do i have",
        "count my documents",
        "number of files in drive",
        "total documents",
        "total number of indexed documents",
        "how many pdfs are there",
        "list my files",
        "show all documents",
        "what documents are available",
    ]
    for q in inv_queries:
        assert api._is_inventory_query(q) is True, f"Expected inventory for: {q}"

    content_queries = [
        "How many documents were used in NeuroRoute's evaluation?",
        "How many files were processed during the experiment?",
        "How many documents does this research paper mention?",
    ]
    for q in content_queries:
        assert api._is_inventory_query(q) is False, f"Expected non-inventory for: {q}"

    class _OneDocVS:
        class _Docstore:
            _dict = {"0": Document(page_content="NeuroRoute", metadata={"file_id": "f1", "file_name": "nr.pdf", "file_type": "application/pdf", "chunk_id": "c1", "source_url": ""})}
        docstore = _Docstore()

    monkeypatch.setattr(api, "BACKEND_DIR", str(tmp_path))
    monkeypatch.setattr(api, "get_user_vectorstore", lambda uid: _OneDocVS())
    monkeypatch.setattr(api, "verify_session_access", lambda email, auth=None: "user_a")
    llm_called = []
    monkeypatch.setattr("query_engine.query_llm_groq", lambda *a, **kw: (llm_called.append(True), iter(["ok"]))[1])

    client = TestClient(api.app)
    for q, expected_substr in [("hi", "Hello!"), ("how many documents are in drive", '"delta": "1"')]:
        p = client.post("/api/chat/prepare", json={"email": "a@example.com", "conversation_id": "c_det", "query": q})
        assert p.status_code == 200
        assert p.json()["needs_dense"] is False
        assert p.json()["needs_rerank"] is False
        tx = p.json()["transaction_id"]
        r = client.post("/api/chat/retrieve", json={"email": "a@example.com", "transaction_id": tx})
        assert r.status_code == 200
        assert r.json()["candidates"] == []
        g = client.post("/api/chat/generate", json={"email": "a@example.com", "transaction_id": tx})
        assert g.status_code == 200
        assert expected_substr in g.text
        assert '"sources": []' in g.text
    assert not llm_called
