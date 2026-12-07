import pytest
from evaluation.metrics import evidence_metrics_at_k


def test_evidence_metrics_at_k():
    retrieved = [
        {"document_id": "d1", "original_text": "Hybrid retrieval combines BM25 and dense search."},
        {"document_id": "d2", "original_text": "Cross-encoders rerank top-20 candidates."},
    ]
    spans = [
        {"document_id": "d1", "text": "combines BM25 and dense search"},
        {"document_id": "d2", "text": "rerank top-20"},
    ]
    res = evidence_metrics_at_k(retrieved, spans, k=2)
    assert res["evidence_recall"] == pytest.approx(1.0)
    assert res["evidence_hit_rate"] == 1.0
    assert res["complete_coverage"] == 1.0

    res_k1 = evidence_metrics_at_k(retrieved, spans, k=1)
    assert res_k1["evidence_recall"] == pytest.approx(0.5)
    assert res_k1["complete_coverage"] == 0.0
