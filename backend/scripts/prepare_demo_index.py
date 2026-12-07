"""Builds the isolated synthetic demo FAISS index from evaluation/datasets/v1."""
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from evaluation.dataset import load_corpus_manifest
from evaluation.index_builder import build_or_load_eval_index


def main():
    dataset_dir = os.path.join(BACKEND_DIR, "evaluation", "datasets", "v1")
    index_dir = os.path.join(BACKEND_DIR, "artifacts", "evaluation", "indexes", "c3_structure_enriched")
    manifest = load_corpus_manifest(dataset_dir)
    _vs, stats = build_or_load_eval_index(
        dataset_dir=dataset_dir,
        manifest=manifest,
        index_dir=index_dir,
        chunking_strategy="structure_aware",
        max_tokens=192,
        overlap_tokens=48,
        contextual_enrichment=True,
    )
    print(f"Demo index ready at {index_dir}: {stats['document_count']} docs, {stats['chunk_count']} chunks")


if __name__ == "__main__":
    main()
