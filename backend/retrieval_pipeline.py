import hashlib
import time
import uuid
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document
from metadata_filters import matches_filters, validate_filters
from rank_fusion import reciprocal_rank_fusion
from reranker import CrossEncoderReranker
from retrieval import retrieve_and_deduplicate_docs
from sparse_retriever import BM25Retriever, find_exact_matches


_BM25_CACHE_MAX_SIZE = 32
_BM25_CACHE: "OrderedDict[tuple, BM25Retriever]" = OrderedDict()


def invalidate_bm25_cache(tenant_id: Optional[str] = None) -> None:
    """Evicts BM25 cache entries for a specific tenant, or clears all if tenant_id is None."""
    if tenant_id is None:
        _BM25_CACHE.clear()
        return
    keys_to_delete = [k for k in _BM25_CACHE if k[0] == tenant_id]
    for k in keys_to_delete:
        _BM25_CACHE.pop(k, None)


def _extract_all_docs_from_faiss(vectorstore) -> List[Document]:
    if hasattr(vectorstore, "docstore") and hasattr(vectorstore.docstore, "_dict"):
        return list(vectorstore.docstore._dict.values())
    return []


def _get_cached_bm25(vectorstore, all_docs: List[Document], tenant_id: str = "default") -> BM25Retriever:
    h = hashlib.sha256()
    for d in all_docs:
        cid = str(d.metadata.get("chunk_id", ""))
        fid = str(d.metadata.get("file_id", ""))
        csum = str(d.metadata.get("content_sha256", "")) or d.page_content[:128]
        h.update(f"{cid}|{fid}|{csum}\n".encode("utf-8", errors="replace"))
    cache_key = (tenant_id, len(all_docs), h.hexdigest())
    cached = _BM25_CACHE.get(cache_key)
    if cached is not None:
        _BM25_CACHE.move_to_end(cache_key)
        return cached
    cached = BM25Retriever(all_docs)
    _BM25_CACHE[cache_key] = cached
    if len(_BM25_CACHE) > _BM25_CACHE_MAX_SIZE:
        _BM25_CACHE.popitem(last=False)
    return cached


def run_retrieval_pipeline(
    vectorstore,
    query: str,
    mode: str = "hybrid_rrf_rerank",
    filters: Optional[Dict[str, str]] = None,
    dense_k: int = 16,
    sparse_k: int = 16,
    rrf_k: int = 60,
    fusion_k: int = 20,
    final_k: int = 8,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    max_context_length: int = 6000,
    bm25_retriever: Optional[BM25Retriever] = None,
    tenant_id: str = "default",
) -> Tuple[List[Document], Dict]:
    """Unified configurable retrieval pipeline with diagnostics trace."""
    t_start = time.perf_counter()
    req_id = str(uuid.uuid4())[:8]
    cleaned_filters = validate_filters(filters)

    trace: Dict = {
        "request_id": req_id,
        "mode": mode,
        "filters": cleaned_filters,
        "exact_match_count": 0,
        "dense_count": 0,
        "sparse_count": 0,
        "reranked": False,
        "fallback_reason": None,
    }

    if not query or not query.strip():
        trace["total_ms"] = 0.0
        return [], trace

    if mode == "legacy_dense":
        docs = retrieve_and_deduplicate_docs(
            vectorstore=vectorstore,
            query=query,
            retrieval_count=final_k,
            max_context_length=max_context_length,
        )
        if cleaned_filters:
            docs = [d for d in docs if matches_filters(d, cleaned_filters)]
        trace["dense_count"] = len(docs)
        trace["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
        return docs[:final_k], trace

    all_docs = bm25_retriever.documents if bm25_retriever else _extract_all_docs_from_faiss(vectorstore)
    allowed_indices = None
    if cleaned_filters and all_docs:
        allowed_indices = {i for i, d in enumerate(all_docs) if matches_filters(d, cleaned_filters)}

    # 1. Exact filename / identifier matching
    eligible_docs = [all_docs[i] for i in allowed_indices] if allowed_indices is not None else all_docs
    exact_docs = find_exact_matches(query, eligible_docs)
    trace["exact_match_count"] = len(exact_docs)

    # 2. Dense retrieval
    dense_docs: List[Document] = []
    if mode in ("dense", "hybrid_rrf", "hybrid_rrf_rerank"):
        fetch_k = dense_k * 3 if cleaned_filters else dense_k
        raw_dense = vectorstore.similarity_search(query, k=fetch_k)
        if cleaned_filters:
            raw_dense = [d for d in raw_dense if matches_filters(d, cleaned_filters)]
        dense_docs = raw_dense[:dense_k]
        trace["dense_count"] = len(dense_docs)

    # 3. Sparse BM25 retrieval
    sparse_docs: List[Document] = []
    if mode in ("bm25", "hybrid_rrf", "hybrid_rrf_rerank"):
        bm25 = bm25_retriever or _get_cached_bm25(vectorstore, all_docs, tenant_id=tenant_id)
        sparse_scored = bm25.retrieve(query, top_k=sparse_k, allowed_indices=allowed_indices)
        sparse_docs = [d for d, _ in sparse_scored]
        trace["sparse_count"] = len(sparse_docs)

    # 4. Candidate merging / RRF
    if mode == "dense":
        candidates = exact_docs + [d for d in dense_docs if d not in exact_docs]
    elif mode == "bm25":
        candidates = exact_docs + [d for d in sparse_docs if d not in exact_docs]
    else:
        rankings = [r for r in [exact_docs, dense_docs, sparse_docs] if r]
        fused = reciprocal_rank_fusion(rankings, k=rrf_k, top_n=fusion_k)
        candidates = [d for d, _ in fused]

    # 5. Cross-encoder reranking
    if mode == "hybrid_rrf_rerank" and candidates:
        t_rr = time.perf_counter()
        reranker = CrossEncoderReranker(model_name=reranker_model)
        reranked, ok, reason = reranker.rerank(query, candidates[:fusion_k], top_k=final_k)
        trace["reranking_ms"] = round((time.perf_counter() - t_rr) * 1000.0, 3)
        trace["reranked"] = ok
        trace["fallback_reason"] = reason
        final_docs = [d for d, _ in reranked]
    else:
        final_docs = candidates[:final_k]

    trace["final_chunk_ids"] = [d.metadata.get("chunk_id") for d in final_docs]
    trace["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
    return final_docs, trace
