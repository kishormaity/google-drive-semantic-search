import os
from evaluation.dataset import load_corpus_manifest
from evaluation.index_builder import build_or_load_eval_index


def test_eval_index_isolated_from_user_data(tmp_path):
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(backend_dir, "evaluation", "datasets", "v1")
    manifest = load_corpus_manifest(dataset_dir)
    idx_dir = str(tmp_path / "isolated_idx")

    vs, stats = build_or_load_eval_index(
        dataset_dir=dataset_dir,
        manifest=manifest,
        index_dir=idx_dir,
        use_fake_embeddings=True,
    )
    assert stats["document_count"] == 20
    assert os.path.exists(os.path.join(idx_dir, "index.faiss"))
    assert "user_data" not in idx_dir
