import time
import uuid
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document
from query_decomposer import decompose_query
from query_router import classify_query_intent, select_retrieval_strategy
from query_transformer import extract_metadata_filters, rewrite_conversational_query
from rank_fusion import reciprocal_rank_fusion
from retrieval_pipeline import run_retrieval_pipeline


def run_adaptive_rag(
    vectorstore,
    query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    explicit_filters: Optional[Dict[str, str]] = None,
    final_k: int = 8,
    max_retries: int = 1,
    max_subqueries: int = 3,
    bm25_retriever=None,
) -> Tuple[List[Document], Dict]:
    """
    Lightweight adaptive RAG orchestrator with routing, rewriting,
    metadata extraction, bounded decomposition, and 1-retry corrective retrieval.
    """
    t0 = time.perf_counter()
    req_id = str(uuid.uuid4())[:8]

    intent, routing_reason = classify_query_intent(query, conversation_history)
    rewrite_info = rewrite_conversational_query(query, conversation_history)
    active_query = rewrite_info["standalone_query"]
    if rewrite_info["rewritten"]:
        intent, routing_reason = classify_query_intent(active_query, None)

    filters = extract_metadata_filters(active_query, explicit_filters)
    mode = select_retrieval_strategy(intent)
    subqueries = decompose_query(active_query, max_subqueries=max_subqueries) if intent == "COMPLEX_QA" else [active_query]

    # Execute retrieval (single or merged subqueries)
    if len(subqueries) > 1:
        rankings = []
        for sq in subqueries:
            docs_sq, _ = run_retrieval_pipeline(
                vectorstore=vectorstore,
                query=sq,
                mode=mode,
                filters=filters,
                final_k=final_k,
                bm25_retriever=bm25_retriever,
            )
            if docs_sq:
                rankings.append(docs_sq)
        fused = reciprocal_rank_fusion(rankings, k=60, top_n=final_k) if rankings else []
        docs = [d for d, _ in fused]
    else:
        docs, _ = run_retrieval_pipeline(
            vectorstore=vectorstore,
            query=active_query,
            mode=mode,
            filters=filters,
            final_k=final_k,
            bm25_retriever=bm25_retriever,
        )

    # Bounded corrective retry if 0 docs returned
    retries = 0
    corrective_action = None
    if not docs and retries < max_retries:
        retries += 1
        corrective_action = "fallback_hybrid_rrf_expanded"
        docs, _ = run_retrieval_pipeline(
            vectorstore=vectorstore,
            query=active_query,
            mode="hybrid_rrf",
            filters=explicit_filters,  # preserve explicit user filters, relax inferred ones
            dense_k=24,
            sparse_k=24,
            final_k=final_k,
            bm25_retriever=bm25_retriever,
        )

    assessment = "SUFFICIENT_EVIDENCE" if docs else "NO_EVIDENCE"
    trace = {
        "request_id": req_id,
        "original_query": query,
        "rewritten_query": active_query if rewrite_info["rewritten"] else None,
        "intent": intent,
        "routing_reason": routing_reason,
        "retrieval_mode": mode,
        "extracted_filters": filters,
        "subqueries": subqueries,
        "retries": retries,
        "corrective_action": corrective_action,
        "assessment": assessment,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return docs, trace
