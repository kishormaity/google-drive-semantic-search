"""Builds the isolated synthetic demo FAISS index from evaluation/datasets/v1."""
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from chunking import chunk_documents
from embeddings_provider import get_embeddings
from evaluation.dataset import load_corpus_manifest
from sync_manager import compute_config_fingerprint, load_manifest, save_manifest_atomic


def main():
    provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001" if provider == "gemini" else "sentence-transformers/all-MiniLM-L6-v2")
    dims = int(os.getenv("EMBEDDING_DIMENSIONS", "768" if provider == "gemini" else "384"))

    default_dir = "c3_gemini_768" if provider == "gemini" else "c3_structure_enriched"
    index_dir = os.getenv("DEMO_INDEX_PATH") or os.path.join(BACKEND_DIR, "artifacts", "evaluation", "indexes", default_dir)

    cfg_fp = compute_config_fingerprint(
        embedding_model=model,
        chunking_strategy="structure_aware",
        chunk_size=192,
        chunk_overlap=48,
        contextual_enrichment=True,
        embedding_provider=provider,
        embedding_dimensions=dims,
    )
    manifest_path = os.path.join(index_dir, "index_manifest.json")
    existing = load_manifest(manifest_path)
    if existing and existing.get("config_fingerprint") == cfg_fp and os.path.exists(os.path.join(index_dir, "index.faiss")):
        print(f"Demo index already compatible at {index_dir}; skipping rebuild.")
        return

    dataset_dir = os.path.join(BACKEND_DIR, "evaluation", "datasets", "v1")
    manifest = load_corpus_manifest(dataset_dir)
    docs = []
    for entry in manifest.documents:
        fpath = os.path.join(dataset_dir, entry.relative_path)
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "file_id": entry.document_id,
                    "file_name": entry.filename,
                    "file_type": "text/markdown",
                    "folder": entry.document_category,
                    "source_url": entry.source_url or "",
                },
            )
        )

    chunks = chunk_documents(
        docs,
        strategy="structure_aware",
        chunk_size=192,
        chunk_overlap=48,
        contextual_enrichment=True,
    )
    embeddings = get_embeddings()
    vs = FAISS.from_documents(chunks, embeddings)
    os.makedirs(index_dir, exist_ok=True)
    vs.save_local(index_dir)
    save_manifest_atomic(
        manifest_path,
        {"schema_version": "1.0", "config_fingerprint": cfg_fp, "documents": {}},
    )
    print(f"Demo index ready at {index_dir}: {len(docs)} docs, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
