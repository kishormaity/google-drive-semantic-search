import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from chunking import chunk_documents

MANIFEST_SCHEMA_VERSION = "1.0"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_config_fingerprint(
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunking_strategy: str = "recursive_char",
    chunk_size: int = 800,
    chunk_overlap: int = 300,
    contextual_enrichment: bool = False,
    embedding_provider: str = "local",
    embedding_dimensions: int = 384,
) -> str:
    raw = f"{embedding_provider}|{embedding_model}|{embedding_dimensions}|{chunking_strategy}|{chunk_size}|{chunk_overlap}|{contextual_enrichment}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_manifest(manifest_path: str) -> Optional[Dict]:
    if not os.path.exists(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            return None
        if "documents" not in data or not isinstance(data["documents"], dict):
            return None
        return data
    except Exception:
        return None


def save_manifest_atomic(manifest_path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(manifest_path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, manifest_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def reconcile_and_sync(
    drive_files: List[Dict],
    fetch_content_fn,
    index_dir: str,
    embeddings,
    listing_complete: bool = True,
    chunking_strategy: str = "recursive_char",
    chunk_size: int = 800,
    chunk_overlap: int = 300,
    contextual_enrichment: bool = False,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Tuple[Optional[FAISS], Dict]:
    """Incremental synchronization with manifest tracking and embedding reuse."""
    t0 = time.perf_counter()
    manifest_path = os.path.join(index_dir, "index_manifest.json")
    old_manifest = load_manifest(manifest_path)
    cfg_fp = compute_config_fingerprint(
        embedding_model, chunking_strategy, chunk_size, chunk_overlap, contextual_enrichment
    )

    config_changed = old_manifest is None or old_manifest.get("config_fingerprint") != cfg_fp
    old_docs = {} if config_changed else old_manifest.get("documents", {})

    stats = {
        "files_discovered": len(drive_files),
        "new_files": 0,
        "modified_files": 0,
        "unchanged_files": 0,
        "deleted_files": 0,
        "failed_files": 0,
        "embedding_calls": 0,
        "chunks_generated": 0,
        "status": "no_changes",
    }

    seen_ids = set()
    new_manifest_docs: Dict[str, Dict] = {}
    all_chunks: List[Document] = []

    for fmeta in drive_files:
        fid = fmeta.get("id")
        if not fid:
            continue
        seen_ids.add(fid)
        fname = fmeta.get("name", "Unknown")
        mtime = fmeta.get("modifiedTime", "")
        prev = old_docs.get(fid)

        # Unchanged check via modifiedTime + file_name
        if prev and prev.get("modified_time") == mtime and prev.get("file_name") == fname and prev.get("chunks"):
            stats["unchanged_files"] += 1
            new_manifest_docs[fid] = prev
            for c in prev["chunks"]:
                all_chunks.append(Document(page_content=c["page_content"], metadata=c["metadata"]))
            continue

        # New or modified: fetch content
        try:
            text = fetch_content_fn(fmeta)
            if text is None:
                stats["failed_files"] += 1
                if prev:
                    new_manifest_docs[fid] = prev
                    for c in prev.get("chunks", []):
                        all_chunks.append(Document(page_content=c["page_content"], metadata=c["metadata"]))
                continue
        except Exception:
            stats["failed_files"] += 1
            if prev:
                new_manifest_docs[fid] = prev
                for c in prev.get("chunks", []):
                    all_chunks.append(Document(page_content=c["page_content"], metadata=c["metadata"]))
            continue

        c_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if prev and prev.get("content_sha256") == c_sha and prev.get("file_name") == fname and prev.get("chunks"):
            stats["unchanged_files"] += 1
            prev["modified_time"] = mtime
            new_manifest_docs[fid] = prev
            for c in prev["chunks"]:
                all_chunks.append(Document(page_content=c["page_content"], metadata=c["metadata"]))
            continue

        if prev:
            stats["modified_files"] += 1
        else:
            stats["new_files"] += 1

        raw_doc = Document(
            page_content=text,
            metadata={
                "file_id": fid,
                "file_name": fname,
                "file_type": fmeta.get("mimeType", "unknown"),
                "source_url": fmeta.get("webViewLink", ""),
                "modified_time": mtime,
            },
        )
        chunks = chunk_documents(
            [raw_doc],
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            contextual_enrichment=contextual_enrichment,
            embedding_model=embedding_model,
            use_tokenizer=(chunking_strategy != "recursive_char"),
        )
        stats["embedding_calls"] += len(chunks)
        stats["chunks_generated"] += len(chunks)
        all_chunks.extend(chunks)

        new_manifest_docs[fid] = {
            "file_id": fid,
            "file_name": fname,
            "mime_type": fmeta.get("mimeType", "unknown"),
            "modified_time": mtime,
            "content_sha256": c_sha,
            "chunk_count": len(chunks),
            "chunks": [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks],
            "last_indexed": _now_iso(),
        }

    # Deletion reconciliation ONLY if listing_complete is True
    if listing_complete and old_docs:
        for old_fid in old_docs:
            if old_fid not in seen_ids:
                stats["deleted_files"] += 1
    elif not listing_complete and old_docs:
        for old_fid, old_rec in old_docs.items():
            if old_fid not in seen_ids:
                new_manifest_docs[old_fid] = old_rec
                for c in old_rec.get("chunks", []):
                    all_chunks.append(Document(page_content=c["page_content"], metadata=c["metadata"]))

    vs = None
    if all_chunks:
        vs = FAISS.from_documents(all_chunks, embeddings)
        os.makedirs(index_dir, exist_ok=True)
        vs.save_local(index_dir)

    manifest_out = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config_fingerprint": cfg_fp,
        "last_sync": _now_iso(),
        "documents": new_manifest_docs,
    }
    save_manifest_atomic(manifest_path, manifest_out)

    changed = stats["new_files"] + stats["modified_files"] + stats["deleted_files"]
    if stats["failed_files"] > 0 and changed > 0:
        stats["status"] = "partial_success"
    elif stats["failed_files"] > 0 and changed == 0:
        stats["status"] = "failure"
    elif changed > 0 or config_changed:
        stats["status"] = "success"
    else:
        stats["status"] = "no_changes"

    stats["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    stats["final_document_count"] = len(new_manifest_docs)
    stats["final_chunk_count"] = len(all_chunks)
    return vs, stats
