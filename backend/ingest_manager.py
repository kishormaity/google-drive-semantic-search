import json
import math
import os
import secrets
import shutil
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple
from fastapi import HTTPException
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

from retrieval_pipeline import invalidate_bm25_cache
from sync_manager import compute_config_fingerprint, save_manifest_atomic

BROWSER_EMBEDDING_REPO = "Xenova/all-MiniLM-L6-v2"
BROWSER_EMBEDDING_REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"
BROWSER_EMBEDDING_DIMS = 384
BROWSER_EMBEDDING_FINGERPRINT = (
    f"wasm|{BROWSER_EMBEDDING_REPO}|{BROWSER_EMBEDDING_REVISION}|q8|{BROWSER_EMBEDDING_DIMS}|mean|l2|3.7.6"
)

TX_TTL_SECONDS = 600
MAX_ACTIVE_TX_PER_USER = 3
MAX_CHUNKS_PER_TX = 2000
DEFAULT_BATCH_SIZE = 8
MAX_VECTOR_BATCH = 32
NORM_TOLERANCE = 0.02

_TX_LOCK = threading.Lock()


class _PlaceholderEmbeddings(Embeddings):
    """Non-invoking Embeddings placeholder for FAISS.from_embeddings() in browser mode."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise RuntimeError("Server-side embed_documents is disabled in browser inference mode.")

    def embed_query(self, text: str) -> List[float]:
        raise RuntimeError("Server-side embed_query is disabled in browser inference mode.")


def _tx_dir(backend_dir: str, user_id: str) -> str:
    d = os.path.join(backend_dir, "user_data", user_id, "ingest_tx")
    os.makedirs(d, exist_ok=True)
    return d


def _tx_path(backend_dir: str, user_id: str, tx_id: str) -> str:
    if not tx_id or ".." in tx_id or "/" in tx_id or "\\" in tx_id or "\x00" in tx_id:
        raise HTTPException(status_code=400, detail="Invalid transaction_id.")
    return os.path.join(_tx_dir(backend_dir, user_id), f"{tx_id}.json")


def _save_tx_atomic(path: str, data: Dict) -> None:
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


def _load_tx(backend_dir: str, user_id: str, tx_id: str) -> Tuple[str, Dict]:
    path = _tx_path(backend_dir, user_id, tx_id)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Ingestion transaction not found.")
    with open(path, "r", encoding="utf-8") as f:
        tx = json.load(f)
    if tx.get("user_id") != user_id:
        raise HTTPException(status_code=403, detail="Forbidden: transaction belongs to another user.")
    if tx.get("status") not in ("committed", "cancelled") and time.time() > tx.get("expires_at", 0):
        tx["status"] = "expired"
        _save_tx_atomic(path, tx)
        raise HTTPException(status_code=410, detail="Ingestion transaction expired.")
    return path, tx


def _cleanup_expired_txs(backend_dir: str, user_id: str) -> int:
    d = _tx_dir(backend_dir, user_id)
    now = time.time()
    active_count = 0
    for fname in os.listdir(d):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(d, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                tx = json.load(f)
            if now > tx.get("expires_at", 0) or tx.get("status") in ("committed", "cancelled", "expired"):
                if now - tx.get("created_at", now) > TX_TTL_SECONDS:
                    os.remove(fpath)
                continue
            active_count += 1
        except Exception:
            pass
    return active_count


def start_ingestion_tx(backend_dir: str, user_id: str, doc_count: int, chunks: List) -> Dict:
    if len(chunks) > MAX_CHUNKS_PER_TX:
        raise HTTPException(status_code=413, detail=f"Chunk count {len(chunks)} exceeds limit ({MAX_CHUNKS_PER_TX}).")
    with _TX_LOCK:
        active = _cleanup_expired_txs(backend_dir, user_id)
        if active >= MAX_ACTIVE_TX_PER_USER:
            raise HTTPException(status_code=429, detail="Too many active ingestion transactions.")
        tx_id = secrets.token_urlsafe(24)
        now = time.time()
        chunk_records = []
        for idx, c in enumerate(chunks):
            cid = str(c.metadata.get("chunk_id") or f"chunk_{idx}")
            chunk_records.append({
                "chunk_id": cid,
                "text": c.page_content,
                "metadata": c.metadata,
            })
        tx = {
            "tx_id": tx_id,
            "user_id": user_id,
            "status": "pending_vectors" if chunk_records else "ready_to_commit",
            "created_at": now,
            "expires_at": now + TX_TTL_SECONDS,
            "total_documents": doc_count,
            "total_chunks": len(chunk_records),
            "batch_size": DEFAULT_BATCH_SIZE,
            "expected_fingerprint": BROWSER_EMBEDDING_FINGERPRINT,
            "chunks": chunk_records,
            "vectors": {},
            "error": None,
        }
        _save_tx_atomic(_tx_path(backend_dir, user_id, tx_id), tx)
        return {
            "transaction_id": tx_id,
            "total_documents": doc_count,
            "total_chunks": len(chunk_records),
            "batch_size": DEFAULT_BATCH_SIZE,
            "expected_fingerprint": BROWSER_EMBEDDING_FINGERPRINT,
            "status": tx["status"],
            "expires_at": tx["expires_at"],
        }


def get_tx_status(backend_dir: str, user_id: str, tx_id: str) -> Dict:
    _, tx = _load_tx(backend_dir, user_id, tx_id)
    accepted = len(tx.get("vectors", {}))
    total = tx.get("total_chunks", 0)
    return {
        "transaction_id": tx_id,
        "status": tx["status"],
        "total_documents": tx.get("total_documents", 0),
        "total_chunks": total,
        "accepted_vectors": accepted,
        "remaining_chunks": max(0, total - accepted),
        "expected_fingerprint": tx.get("expected_fingerprint"),
        "expires_at": tx.get("expires_at"),
        "error": tx.get("error"),
    }


def get_tx_batch(backend_dir: str, user_id: str, tx_id: str, offset: int = 0, limit: int = DEFAULT_BATCH_SIZE) -> Dict:
    if offset < 0 or limit < 1 or limit > MAX_VECTOR_BATCH:
        raise HTTPException(status_code=400, detail="Invalid pagination parameters.")
    _, tx = _load_tx(backend_dir, user_id, tx_id)
    chunks = tx.get("chunks", [])
    sliced = chunks[offset:offset + limit]
    return {
        "transaction_id": tx_id,
        "offset": offset,
        "limit": limit,
        "total_chunks": len(chunks),
        "items": [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in sliced],
    }


def _validate_vector(vec: List[float]) -> List[float]:
    if not isinstance(vec, list) or len(vec) != BROWSER_EMBEDDING_DIMS:
        raise HTTPException(status_code=400, detail=f"Vector must have exactly {BROWSER_EMBEDDING_DIMS} dimensions.")
    out: List[float] = []
    sum_sq = 0.0
    for v in vec:
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise HTTPException(status_code=400, detail="Vector contains non-finite or non-numeric values.")
        fv = float(v)
        out.append(fv)
        sum_sq += fv * fv
    norm = math.sqrt(sum_sq)
    if abs(norm - 1.0) > NORM_TOLERANCE:
        raise HTTPException(status_code=400, detail=f"Vector is not L2-normalized (norm={norm:.4f}).")
    return out


def submit_tx_vectors(
    backend_dir: str,
    user_id: str,
    tx_id: str,
    fingerprint: str,
    items: List[Dict],
) -> Dict:
    if fingerprint != BROWSER_EMBEDDING_FINGERPRINT:
        raise HTTPException(status_code=400, detail="Embedding fingerprint mismatch.")
    if not items or len(items) > MAX_VECTOR_BATCH:
        raise HTTPException(status_code=400, detail=f"Batch must contain 1..{MAX_VECTOR_BATCH} items.")

    with _TX_LOCK:
        path, tx = _load_tx(backend_dir, user_id, tx_id)
        if tx["status"] in ("committed", "cancelled"):
            raise HTTPException(status_code=409, detail=f"Transaction already {tx['status']}.")
        valid_ids = {c["chunk_id"] for c in tx.get("chunks", [])}
        vectors = tx.setdefault("vectors", {})

        for item in items:
            cid = item.get("chunk_id")
            if cid not in valid_ids:
                raise HTTPException(status_code=400, detail=f"Unknown chunk_id: {cid}")
            validated = _validate_vector(item.get("vector"))
            if cid in vectors:
                if vectors[cid] != validated:
                    raise HTTPException(status_code=409, detail=f"Conflicting vector submission for chunk_id: {cid}")
                continue
            vectors[cid] = validated

        if len(vectors) == tx["total_chunks"]:
            tx["status"] = "ready_to_commit"
        _save_tx_atomic(path, tx)
        return {
            "transaction_id": tx_id,
            "accepted_vectors": len(vectors),
            "remaining_chunks": max(0, tx["total_chunks"] - len(vectors)),
            "status": tx["status"],
        }


def commit_tx(backend_dir: str, user_id: str, tx_id: str) -> Tuple[Optional[FAISS], Dict]:
    with _TX_LOCK:
        path, tx = _load_tx(backend_dir, user_id, tx_id)
        if tx["status"] == "committed":
            raise HTTPException(status_code=409, detail="Transaction already committed.")
        if tx["status"] == "cancelled":
            raise HTTPException(status_code=409, detail="Transaction was cancelled.")

        chunks = tx.get("chunks", [])
        vectors = tx.get("vectors", {})
        if len(vectors) != len(chunks):
            raise HTTPException(
                status_code=400,
                detail=f"Incomplete vectors: {len(vectors)}/{len(chunks)} chunks embedded.",
            )

        index_path = os.path.join(backend_dir, "user_data", user_id, "faiss_index")
        vs = None
        if chunks:
            text_embeddings = [(c["text"], vectors[c["chunk_id"]]) for c in chunks]
            metadatas = [c["metadata"] for c in chunks]
            vs = FAISS.from_embeddings(
                text_embeddings=text_embeddings,
                embedding=_PlaceholderEmbeddings(),
                metadatas=metadatas,
            )
            tmp_dir = tempfile.mkdtemp(dir=os.path.dirname(index_path))
            try:
                vs.save_local(tmp_dir)
                cfg_fp = compute_config_fingerprint(
                    embedding_model=BROWSER_EMBEDDING_REPO,
                    chunking_strategy="structure_aware",
                    chunk_size=192,
                    chunk_overlap=48,
                    contextual_enrichment=True,
                    embedding_provider="browser",
                    embedding_dimensions=BROWSER_EMBEDDING_DIMS,
                )
                save_manifest_atomic(
                    os.path.join(tmp_dir, "index_manifest.json"),
                    {
                        "schema_version": "1.0",
                        "embedding_provider": "browser",
                        "embedding_model": BROWSER_EMBEDDING_REPO,
                        "embedding_revision": BROWSER_EMBEDDING_REVISION,
                        "browser_fingerprint": BROWSER_EMBEDDING_FINGERPRINT,
                        "config_fingerprint": cfg_fp,
                        "quantization": "q8",
                        "dimensions": BROWSER_EMBEDDING_DIMS,
                        "pooling": "mean",
                        "normalization": "l2",
                        "documents": {},
                    },
                )
                if os.path.exists(index_path):
                    shutil.rmtree(index_path)
                os.replace(tmp_dir, index_path)
            except Exception:
                if os.path.exists(tmp_dir):
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

        tx["status"] = "committed"
        tx["chunks"] = []
        tx["vectors"] = {}
        _save_tx_atomic(path, tx)
        invalidate_bm25_cache(user_id)
        return vs, {
            "transaction_id": tx_id,
            "status": "committed",
            "total_chunks": len(chunks),
            "expected_fingerprint": BROWSER_EMBEDDING_FINGERPRINT,
        }


def cancel_tx(backend_dir: str, user_id: str, tx_id: str) -> Dict:
    with _TX_LOCK:
        path, tx = _load_tx(backend_dir, user_id, tx_id)
        if tx["status"] == "committed":
            raise HTTPException(status_code=409, detail="Cannot cancel a committed transaction.")
        tx["status"] = "cancelled"
        tx["chunks"] = []
        tx["vectors"] = {}
        _save_tx_atomic(path, tx)
        return {"transaction_id": tx_id, "status": "cancelled"}
