from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from metadata_filters import filter_documents, validate_filters
from rank_fusion import reciprocal_rank_fusion
from reranker import CrossEncoderReranker
from retrieval_pipeline import run_retrieval_pipeline
from sparse_retriever import BM25Retriever, find_exact_matches, lexical_tokenize


def test_lexical_tokenize_preserves_identifiers():
    toks = lexical_tokenize("Find hybrid_retrieval_design.md and RAG-EXP-004")
    assert "hybrid_retrieval_design.md" in toks
    assert "rag-exp-004" in toks
    assert "rag" in toks


def test_bm25_and_exact_match():
    docs = [
        Document(page_content="Experiment RAG-EXP-004 uses RRF.", metadata={"file_id": "d1", "file_name": "hybrid_retrieval_design.md", "chunk_id": "c1", "folder": "retrieval", "modified_time": "2026-11-10T00:00:00Z"}),
        Document(page_content="Security prompt injection defense.", metadata={"file_id": "d2", "file_name": "prompt_injection_defense.md", "chunk_id": "c2", "folder": "security", "modified_time": "2026-11-17T00:00:00Z"}),
        Document(page_content="FastAPI backend architecture notes.", metadata={"file_id": "d3", "file_name": "python_backend_design.md", "chunk_id": "c3", "folder": "engineering", "modified_time": "2026-11-08T00:00:00Z"}),
    ]
    bm25 = BM25Retriever(docs)
    res = bm25.retrieve("RAG-EXP-004", top_k=2)
    assert len(res) == 1
    assert res[0][0].metadata["file_id"] == "d1"

    exact = find_exact_matches("Find hybrid_retrieval_design.md", docs)
    assert len(exact) == 1 and exact[0].metadata["file_id"] == "d1"


def test_metadata_filters_and_validation():
    docs = [
        Document(page_content="A", metadata={"file_id": "d1", "folder": "security", "modified_time": "2026-11-17T10:00:00Z"}),
        Document(page_content="B", metadata={"file_id": "d2", "folder": "meetings", "modified_time": "2026-10-25T10:00:00Z"}),
    ]
    filtered = filter_documents(docs, {"folder": "security", "modified_from": "2026-11-01", "modified_to": "2026-11-30"})
    assert len(filtered) == 1 and filtered[0].metadata["file_id"] == "d1"
    with pytest.raises(ValueError):
        validate_filters({"modified_from": "2026-12-01", "modified_to": "2026-11-01"})


def test_rrf_manual_calculation():
    d1 = Document(page_content="A", metadata={"chunk_id": "c1"})
    d2 = Document(page_content="B", metadata={"chunk_id": "c2"})
    fused = reciprocal_rank_fusion([[d1, d2], [d2]], k=60, top_n=2)
    # c2 appears at rank 2 (1/62) and rank 1 (1/61) -> higher than c1 (1/61)
    assert fused[0][0].metadata["chunk_id"] == "c2"
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_reranker_fallback_and_pipeline(fake_embeddings):
    docs = [
        Document(page_content="Alpha dense", metadata={"file_id": "d1", "chunk_id": "c1"}),
        Document(page_content="Beta sparse", metadata={"file_id": "d2", "chunk_id": "c2"}),
    ]
    vs = FAISS.from_documents(docs, fake_embeddings)
    with patch("reranker.get_cross_encoder", side_effect=RuntimeError("Model offline")):
        out, trace = run_retrieval_pipeline(vs, "Alpha", mode="hybrid_rrf_rerank", final_k=2)
    assert len(out) == 2
    assert trace["reranked"] is False
    assert "Model offline" in trace["fallback_reason"]
