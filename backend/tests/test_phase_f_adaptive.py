from unittest.mock import patch
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from adaptive_pipeline import run_adaptive_rag
from query_decomposer import decompose_query
from query_router import classify_query_intent, select_retrieval_strategy
from query_transformer import extract_metadata_filters, rewrite_conversational_query


def test_intent_classification_and_routing():
    i1, _ = classify_query_intent("Find hybrid_retrieval_design.md")
    assert i1 == "EXACT_LOOKUP"
    assert select_retrieval_strategy(i1) == "bm25"

    i2, _ = classify_query_intent("Find security folder documents modified in November 2026")
    assert i2 == "METADATA_SEARCH"

    i3, _ = classify_query_intent("Compare retrieval in Project Alpha and Project Beta")
    assert i3 == "COMPLEX_QA"

    i4, _ = classify_query_intent("How much latency does it add?", [{"role": "user", "content": "Cross-encoder reranking"}])
    assert i4 == "CONVERSATIONAL_FOLLOWUP"


def test_conversational_rewriting_and_metadata_extraction():
    rw = rewrite_conversational_query("How much latency does it add?", [{"role": "user", "content": "Cross-encoder reranking"}])
    assert rw["rewritten"] is True
    assert "Cross-encoder reranking" in rw["standalone_query"]

    filters = extract_metadata_filters("Find security folder documents modified in November 2026")
    assert filters["folder"] == "security"
    assert filters["modified_from"] == "2026-11-01"
    assert filters["modified_to"] == "2026-11-30"


def test_query_decomposition_capped():
    subs = decompose_query("Compare retrieval in Project Alpha and Project Beta", max_subqueries=3)
    assert subs == ["retrieval in Project Alpha", "retrieval in Project Beta"]


def test_adaptive_corrective_retry_and_budget(fake_embeddings):
    docs = [
        Document(page_content="Security prompt injection defense.", metadata={"file_id": "d1", "chunk_id": "c1", "folder": "security", "modified_time": "2026-11-17T00:00:00Z"}),
        Document(page_content="FastAPI backend design.", metadata={"file_id": "d2", "chunk_id": "c2", "folder": "engineering", "modified_time": "2026-11-08T00:00:00Z"}),
        Document(page_content="Hybrid retrieval RRF.", metadata={"file_id": "d3", "chunk_id": "c3", "folder": "retrieval", "modified_time": "2026-11-10T00:00:00Z"}),
    ]
    vs = FAISS.from_documents(docs, fake_embeddings)
    # First call returns empty, corrective retry returns d1
    with patch("adaptive_pipeline.run_retrieval_pipeline", side_effect=[([], {}), ([docs[0]], {})]):
        out, trace = run_adaptive_rag(vs, "security", max_retries=1)
    assert len(out) == 1
    assert trace["retries"] == 1
    assert trace["corrective_action"] == "fallback_hybrid_rrf_expanded"
