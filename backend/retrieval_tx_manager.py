import json
import math
import os
import secrets
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple
from fastapi import HTTPException
from langchain_core.documents import Document

from ingest_manager import (
    BROWSER_EMBEDDING_FINGERPRINT,
    _validate_vector,
)
from rank_fusion import reciprocal_rank_fusion
from retrieval_pipeline import _extract_all_docs_from_faiss, _get_cached_bm25

BROWSER_RERANKER_REPO = "Xenova/ms-marco-MiniLM-L-6-v2"
BROWSER_RERANKER_REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
BROWSER_RERANKER_FINGERPRINT = (
    f"wasm|{BROWSER_RERANKER_REPO}|{BROWSER_RERANKER_REVISION}|q8|3.7.6"
)

RTX_TTL_SECONDS = 300
MAX_ACTIVE_RTX_PER_USER = 5
MAX_CANDIDATES = 20

_RTX_LOCK = threading.Lock()


def _rtx_dir(backend_dir: str, user_id: str) -> str:
    d = os.path.join(backend_dir, "user_data", user_id, "retrieval_tx")
    os.makedirs(d, exist_ok=True)
    return d


def _rtx_path(backend_dir: str, user_id: str, tx_id: str) -> str:
    if not tx_id or ".." in tx_id or "/" in tx_id or "\\" in tx_id or "\x00" in tx_id:
        raise HTTPException(status_code=400, detail="Invalid retrieval transaction_id.")
    return os.path.join(_rtx_dir(backend_dir, user_id), f"{tx_id}.json")


def _save_rtx_atomic(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _load_rtx(backend_dir: str, user_id: str, tx_id: str) -> Tuple[str, Dict]:
    path = _rtx_path(backend_dir, user_id, tx_id)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Retrieval transaction not found.")
    with open(path, "r", encoding="utf-8") as f:
        tx = json.load(f)
    if tx.get("user_id") != user_id:
        raise HTTPException(status_code=403, detail="Forbidden: retrieval transaction belongs to another user.")
    if tx.get("status") not in ("completed", "cancelled") and time.time() > tx.get("expires_at", 0):
        tx["status"] = "expired"
        _save_rtx_atomic(path, tx)
        raise HTTPException(status_code=410, detail="Retrieval transaction expired.")
    return path, tx


def _cleanup_expired_rtxs(backend_dir: str, user_id: str) -> int:
    d = _rtx_dir(backend_dir, user_id)
    now = time.time()
    active = 0
    for fname in os.listdir(d):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(d, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                tx = json.load(f)
            if now > tx.get("expires_at", 0) or tx.get("status") in ("completed", "cancelled", "expired"):
                if now - tx.get("created_at", now) > RTX_TTL_SECONDS:
                    os.remove(fpath)
                continue
            active += 1
        except Exception:
            pass
    return active


def prepare_retrieval_tx(
    backend_dir: str,
    user_id: str,
    conversation_id: str,
    query: str,
    prior_history: Optional[List[Dict]] = None,
) -> Dict:
    from query_router import classify_query_intent, select_retrieval_strategy
    from query_transformer import rewrite_conversational_query

    from api import _is_greeting_query, _is_inventory_query
    if _is_greeting_query(query):
        rewritten = query
        mode = "greeting"
        needs_dense = False
        needs_rerank = False
    elif _is_inventory_query(query):
        rewritten = query
        mode = "metadata_inventory"
        needs_dense = False
        needs_rerank = False
    else:
        rewritten = query
        if prior_history:
            try:
                rw_result = rewrite_conversational_query(query, prior_history)
                if isinstance(rw_result, dict):
                    rewritten = rw_result.get("standalone_query") or query
                elif isinstance(rw_result, str) and rw_result.strip():
                    rewritten = rw_result
            except Exception:
                rewritten = query

        intent, _ = classify_query_intent(rewritten, prior_history)
        mode = select_retrieval_strategy(intent)
        needs_dense = mode != "bm25"
        needs_rerank = mode in ("hybrid_rrf_rerank", "adaptive")

    with _RTX_LOCK:
        active = _cleanup_expired_rtxs(backend_dir, user_id)
        if active >= MAX_ACTIVE_RTX_PER_USER:
            raise HTTPException(status_code=429, detail="Too many active retrieval transactions.")
        tx_id = secrets.token_urlsafe(24)
        now = time.time()
        tx = {
            "tx_id": tx_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "query": query,
            "rewritten_query": rewritten,
            "route": mode,
            "needs_dense": needs_dense,
            "needs_rerank": needs_rerank,
            "status": "prepared",
            "created_at": now,
            "expires_at": now + RTX_TTL_SECONDS,
            "expected_embedding_fingerprint": BROWSER_EMBEDDING_FINGERPRINT,
            "expected_reranker_fingerprint": BROWSER_RERANKER_FINGERPRINT,
            "candidates": [],
        }
        _save_rtx_atomic(_rtx_path(backend_dir, user_id, tx_id), tx)
        return {
            "transaction_id": tx_id,
            "route": mode,
            "rewritten_query": rewritten,
            "needs_dense": needs_dense,
            "needs_rerank": needs_rerank,
            "expected_embedding_fingerprint": BROWSER_EMBEDDING_FINGERPRINT,
            "expected_reranker_fingerprint": BROWSER_RERANKER_FINGERPRINT,
            "status": "prepared",
            "expires_at": tx["expires_at"],
        }


def _filter_docs_by_document_hint(query: str, dense_docs: List[Document], sparse_docs: List[Document], all_docs: List[Document]) -> Tuple[List[Document], List[Document]]:
    """
    If the query explicitly targets a specific document (e.g. 'my resume', 'cv', or a known filename),
    filter dense and sparse candidates to matching file_name(s) before RRF and reranking.
    If a targeted document hint is present but no indexed document matches, return empty lists
    so the pipeline abstains rather than attributing unrelated documents.
    """
    import re
    ql = (query or "").lower()
    hint_terms = []
    if re.search(r"\b(my\s+resume|the\s+resume|in\s+resume|resume)\b", ql):
        hint_terms.append("resume")
    if re.search(r"\b(my\s+cv|the\s+cv)\b", ql):
        hint_terms.append("cv")

    # Also check if any indexed file_name (or stem >= 4 chars) is explicitly named in the query
    if not hint_terms:
        seen_names = set()
        for d in all_docs:
            fname = (d.metadata.get("file_name") or "").lower()
            if fname and fname not in seen_names:
                seen_names.add(fname)
                stem = os.path.splitext(fname)[0]
                if fname in ql or (len(stem) >= 4 and re.search(rf"\b{re.escape(stem)}\b", ql)):
                    hint_terms.append(stem)

    if not hint_terms:
        return dense_docs, sparse_docs

    def _matches(d: Document) -> bool:
        fname = (d.metadata.get("file_name") or "").lower()
        return any(term in fname for term in hint_terms)

    return [d for d in dense_docs if _matches(d)], [d for d in sparse_docs if _matches(d)]


def execute_retrieval_tx(
    backend_dir: str,
    user_id: str,
    tx_id: str,
    vectorstore,
    query_vector: Optional[List[float]] = None,
    embedding_fingerprint: Optional[str] = None,
) -> Dict:
    with _RTX_LOCK:
        path, tx = _load_rtx(backend_dir, user_id, tx_id)
        if tx["status"] != "prepared":
            raise HTTPException(status_code=409, detail=f"Invalid transaction state: {tx['status']}")

        if tx.get("route") in ("greeting", "metadata_inventory"):
            tx["candidates"] = []
            tx["status"] = "ready_to_generate"
            _save_rtx_atomic(path, tx)
            return {
                "transaction_id": tx_id,
                "status": tx["status"],
                "needs_rerank": False,
                "rewritten_query": tx["rewritten_query"],
                "expected_reranker_fingerprint": BROWSER_RERANKER_FINGERPRINT,
                "candidates": [],
            }

        if tx["needs_dense"]:
            if embedding_fingerprint != BROWSER_EMBEDDING_FINGERPRINT:
                raise HTTPException(status_code=400, detail="Embedding fingerprint mismatch.")
            validated_vec = _validate_vector(query_vector)
            dense_docs = vectorstore.similarity_search_by_vector(validated_vec, k=16)
        else:
            dense_docs = []

        all_docs = _extract_all_docs_from_faiss(vectorstore)
        bm25 = _get_cached_bm25(vectorstore, all_docs, tenant_id=user_id)
        sparse_scored = bm25.retrieve(tx["rewritten_query"], top_k=16)
        sparse_docs = [d for d, _ in sparse_scored]

        dense_docs, sparse_docs = _filter_docs_by_document_hint(tx["query"], dense_docs, sparse_docs, all_docs)

        if dense_docs and sparse_docs:
            fused = reciprocal_rank_fusion([dense_docs, sparse_docs], k=60)[:MAX_CANDIDATES]
            candidates = [d for d, _ in fused]
        else:
            candidates = (dense_docs or sparse_docs)[:MAX_CANDIDATES]

        stored = []
        for idx, d in enumerate(candidates):
            cid = str(d.metadata.get("chunk_id") or f"cand_{idx}")
            stored.append({
                "chunk_id": cid,
                "page_content": d.page_content,
                "metadata": d.metadata,
            })

        tx["candidates"] = stored
        tx["status"] = "retrieved" if tx["needs_rerank"] else "ready_to_generate"
        _save_rtx_atomic(path, tx)

        return {
            "transaction_id": tx_id,
            "status": tx["status"],
            "needs_rerank": tx["needs_rerank"],
            "rewritten_query": tx["rewritten_query"],
            "expected_reranker_fingerprint": BROWSER_RERANKER_FINGERPRINT,
            "candidates": [
                {"chunk_id": c["chunk_id"], "text": (c["metadata"].get("original_text") or c["page_content"])[:1500]}
                for c in stored
            ] if tx["needs_rerank"] else [],
        }


def finalize_retrieval_candidates(
    backend_dir: str,
    user_id: str,
    tx_id: str,
    reranker_fingerprint: Optional[str] = None,
    scores: Optional[List[Dict]] = None,
) -> Tuple[Dict, List[Document]]:
    with _RTX_LOCK:
        path, tx = _load_rtx(backend_dir, user_id, tx_id)
        if tx["status"] not in ("retrieved", "ready_to_generate"):
            raise HTTPException(status_code=409, detail=f"Invalid transaction state for generation: {tx['status']}")

        stored = tx.get("candidates", [])
        cand_map = {c["chunk_id"]: c for c in stored}

        if tx["needs_rerank"] and stored:
            if reranker_fingerprint != BROWSER_RERANKER_FINGERPRINT:
                raise HTTPException(status_code=400, detail="Reranker fingerprint mismatch.")
            if not scores or len(scores) != len(stored):
                raise HTTPException(status_code=400, detail="Missing or incomplete reranker scores.")
            seen = set()
            ordered_pairs = []
            for item in scores:
                cid = item.get("chunk_id")
                sc = item.get("score")
                if cid not in cand_map:
                    raise HTTPException(status_code=400, detail=f"Unauthorized candidate chunk_id: {cid}")
                if cid in seen:
                    raise HTTPException(status_code=400, detail=f"Duplicate candidate chunk_id: {cid}")
                if not isinstance(sc, (int, float)) or isinstance(sc, bool) or not math.isfinite(float(sc)):
                    raise HTTPException(status_code=400, detail="Non-finite reranker score.")
                seen.add(cid)
                ordered_pairs.append((float(sc), cand_map[cid]))
            ordered_pairs.sort(key=lambda x: -x[0])
            final_records = [rec for _, rec in ordered_pairs[:8]]
        else:
            final_records = stored[:8]

        tx["status"] = "completed"
        tx["candidates"] = []
        _save_rtx_atomic(path, tx)

        docs = [Document(page_content=r["page_content"], metadata=r["metadata"]) for r in final_records]
        return tx, docs
