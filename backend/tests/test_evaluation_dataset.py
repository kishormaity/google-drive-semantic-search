import os
from evaluation.dataset import load_dataset


def test_v1_dataset_loads_and_validates():
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(backend_dir, "evaluation", "datasets", "v1")
    manifest, queries, judgments = load_dataset(dataset_dir, split="all")
    assert len(manifest.documents) == 20
    assert len(queries) == 42
    dev_q = [q for q in queries if q.split == "dev"]
    test_q = [q for q in queries if q.split == "test"]
    assert len(dev_q) == 25
    assert len(test_q) == 17
    assert sum(1 for q in queries if not q.answerable) == 4
    assert len(judgments) >= 38
