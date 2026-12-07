import json
import os
import time
from typing import Dict, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from chunking import chunk_documents
from evaluation.schemas import CorpusManifest


def get_embeddings(model_name: str, use_fake: bool = False):
    if use_fake:
        import hashlib
        class _FakeEmb:
            def _e(self, t: str):
                d = hashlib.sha256(t.encode("utf-8")).digest()
                return [b / 255.0 for b in d[:16]]
            def embed_documents(self, texts): return [self._e(t) for t in texts]
            def embed_query(self, text): return self._e(text)
            def __call__(self, text): return self._e(text)
        return _FakeEmb()
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model_name)


def build_or_load_eval_index(
    dataset_dir: str,
    manifest: CorpusManifest,
    index_dir: str,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunking_strategy: str = "recursive_char",
    chunk_size: int = 800,
    chunk_overlap: int = 300,
    max_tokens: int = 192,
    overlap_tokens: int = 48,
    contextual_enrichment: bool = False,
    rebuild: bool = False,
    use_fake_embeddings: bool = False,
) -> Tuple[FAISS, Dict]:
    """Builds or loads an isolated FAISS index for evaluation without touching user_data/."""
    os.makedirs(index_dir, exist_ok=True)
    meta_path = os.path.join(index_dir, "eval_index_meta.json")
    faiss_file = os.path.join(index_dir, "index.faiss")

    t_model_start = time.perf_counter()
    embeddings = get_embeddings(embedding_model, use_fake=use_fake_embeddings)
    model_load_ms = (time.perf_counter() - t_model_start) * 1000.0

    if not rebuild and os.path.exists(faiss_file) and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            saved_meta = json.load(f)
        if (
            saved_meta.get("corpus_hash") == manifest.corpus_hash
            and saved_meta.get("embedding_model") == embedding_model
            and saved_meta.get("chunking_strategy", "recursive_char") == chunking_strategy
            and saved_meta.get("chunk_size") == chunk_size
            and saved_meta.get("chunk_overlap") == chunk_overlap
            and saved_meta.get("max_tokens", 192) == max_tokens
            and saved_meta.get("contextual_enrichment", False) == contextual_enrichment
        ):
            t_load = time.perf_counter()
            vs = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
            saved_meta["index_load_ms"] = round((time.perf_counter() - t_load) * 1000.0, 3)
            saved_meta["model_load_ms"] = round(model_load_ms, 3)
            saved_meta["reused"] = True
            return vs, saved_meta

    raw_docs = []
    total_chars = 0
    for doc_entry in manifest.documents:
        doc_path = os.path.join(dataset_dir, doc_entry.relative_path)
        with open(doc_path, "r", encoding="utf-8") as f:
            text = f.read()
        total_chars += len(text)
        raw_docs.append(
            Document(
                page_content=text,
                metadata={
                    "file_id": doc_entry.document_id,
                    "file_name": doc_entry.filename,
                    "file_type": doc_entry.mime_type,
                    "modified_time": doc_entry.modified_time,
                    "folder": doc_entry.folder,
                },
            )
        )

    chunks = chunk_documents(
        raw_docs,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        contextual_enrichment=contextual_enrichment,
        embedding_model=embedding_model,
        use_tokenizer=not use_fake_embeddings,
    )

    t_build = time.perf_counter()
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(index_dir)
    build_ms = (time.perf_counter() - t_build) * 1000.0

    token_counts = [c.metadata.get("token_count", 0) for c in chunks]
    truncated_count = sum(1 for tc in token_counts if tc > 256)

    stats = {
        "corpus_hash": manifest.corpus_hash,
        "embedding_model": embedding_model,
        "chunking_strategy": chunking_strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "max_tokens": max_tokens,
        "overlap_tokens": overlap_tokens,
        "contextual_enrichment": contextual_enrichment,
        "document_count": len(raw_docs),
        "total_chars": total_chars,
        "chunk_count": len(chunks),
        "mean_token_count": round(sum(token_counts) / (len(token_counts) or 1), 2),
        "max_token_count": max(token_counts) if token_counts else 0,
        "truncation_rate": round(truncated_count / (len(token_counts) or 1), 4),
        "model_load_ms": round(model_load_ms, 3),
        "index_build_ms": round(build_ms, 3),
        "reused": False,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return vs, stats
