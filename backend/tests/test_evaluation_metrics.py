import pytest
from evaluation.metrics import (
    hit_rate_at_k,
    multi_doc_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_manual_example_metrics():
    gt = ["doc_A", "doc_C"]
    retrieved = ["doc_B", "doc_A", "doc_D", "doc_C"]
    assert precision_at_k(retrieved, gt, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, gt, 3) == pytest.approx(1 / 2)
    assert hit_rate_at_k(retrieved, gt, 3) == 1.0
    assert reciprocal_rank(retrieved, gt) == pytest.approx(1 / 2)
    assert recall_at_k(retrieved, gt, 4) == pytest.approx(1.0)


def test_duplicate_docs_deduplicated_in_metrics():
    gt = ["doc_A", "doc_C"]
    retrieved = ["doc_A", "doc_A", "doc_A", "doc_C"]
    assert precision_at_k(retrieved, gt, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, gt, 2) == pytest.approx(1.0)


def test_empty_and_no_relevant():
    assert precision_at_k([], ["doc_A"], 3) == 0.0
    assert recall_at_k(["doc_A"], [], 3) == 0.0
    assert hit_rate_at_k(["doc_B"], ["doc_A"], 3) == 0.0
    assert reciprocal_rank(["doc_B"], ["doc_A"]) == 0.0


def test_ndcg_ideal_and_zero():
    graded = {"doc_A": 3, "doc_B": 2}
    assert ndcg_at_k(["doc_A", "doc_B"], graded, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["doc_B", "doc_A"], graded, 2) < 1.0
    assert ndcg_at_k(["doc_A"], {}, 2) == 0.0


def test_multi_doc_and_invalid_k():
    cov = multi_doc_coverage(["doc_A", "doc_B"], ["doc_A", "doc_C"], 2)
    assert cov["fraction"] == pytest.approx(0.5)
    assert cov["complete"] == 0.0
    with pytest.raises(ValueError):
        precision_at_k(["doc_A"], ["doc_A"], 0)
