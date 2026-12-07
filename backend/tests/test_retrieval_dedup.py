from langchain_community.vectorstores import FAISS
from retrieval import retrieve_and_deduplicate_docs


def test_distinct_chunks_same_file_retained(synthetic_chunks, fake_embeddings):
    """Regression test for Task A2: distinct chunks from the same file_id must survive deduplication."""
    vs = FAISS.from_documents(synthetic_chunks, fake_embeddings)
    results = retrieve_and_deduplicate_docs(vs, "Alice ML Engineer Hybrid RAG", retrieval_count=4)
    file_1_chunks = [d for d in results if d.metadata.get("file_id") == "file_1"]
    assert len(file_1_chunks) == 2, f"Expected 2 distinct chunks from file_1, got {len(file_1_chunks)}"


def test_exact_duplicate_chunks_deduplicated(synthetic_chunks, fake_embeddings):
    """Exact duplicate chunks returned by 4-way retrieval must be deduplicated."""
    vs = FAISS.from_documents(synthetic_chunks, fake_embeddings)
    results = retrieve_and_deduplicate_docs(vs, "Alice", retrieval_count=4)
    chunk_keys = [(d.metadata.get("file_id"), d.metadata.get("chunk_id")) for d in results]
    assert len(chunk_keys) == len(set(chunk_keys)), "Duplicate (file_id, chunk_id) pairs found"
