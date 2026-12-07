from typing import List, Optional
from evaluation.schemas import RetrievedChunk
from retrieval_pipeline import run_retrieval_pipeline


def retrieve_for_evaluation(
    vectorstore,
    query_id: str,
    query: str,
    retrieval_count: int = 8,
    max_context_length: int = 6000,
    retrieval_mode: str = "legacy_dense",
    bm25_retriever=None,
    filters: Optional[dict] = None,
) -> List[RetrievedChunk]:
    """Adapter calling the unified retrieval_pipeline or adaptive_pipeline."""
    if retrieval_mode == "adaptive":
        from adaptive_pipeline import run_adaptive_rag
        docs, _trace = run_adaptive_rag(
            vectorstore=vectorstore,
            query=query,
            explicit_filters=filters,
            final_k=retrieval_count,
            bm25_retriever=bm25_retriever,
        )
    else:
        docs, _trace = run_retrieval_pipeline(
            vectorstore=vectorstore,
            query=query,
            mode=retrieval_mode,
            filters=filters,
            final_k=retrieval_count,
            max_context_tokens=max_context_length,
            bm25_retriever=bm25_retriever,
        ) if False else run_retrieval_pipeline(
            vectorstore=vectorstore,
            query=query,
            mode=retrieval_mode,
            filters=filters,
            final_k=retrieval_count,
            max_context_length=max_context_length,
            bm25_retriever=bm25_retriever,
        )
    results: List[RetrievedChunk] = []
    for rank, doc in enumerate(docs, start=1):
        meta = doc.metadata if hasattr(doc, "metadata") and isinstance(doc.metadata, dict) else {}
        results.append(
            RetrievedChunk(
                query_id=query_id,
                document_id=meta.get("file_id", "unknown"),
                chunk_id=meta.get("chunk_id"),
                rank=rank,
                content=doc.page_content,
                score=None,
                strategy=retrieval_mode,
                metadata=meta,
            )
        )
    return results
