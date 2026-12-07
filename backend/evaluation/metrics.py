import math
from typing import Dict, List, Sequence


def _dedup_preserve_order(doc_ids: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def precision_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    rel_set = set(relevant_doc_ids)
    top_k = _dedup_preserve_order(retrieved_doc_ids)[:k]
    hits = sum(1 for d in top_k if d in rel_set)
    return hits / k


def recall_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    rel_set = set(relevant_doc_ids)
    if not rel_set:
        return 0.0
    top_k = _dedup_preserve_order(retrieved_doc_ids)[:k]
    hits = sum(1 for d in top_k if d in rel_set)
    return hits / len(rel_set)


def hit_rate_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    rel_set = set(relevant_doc_ids)
    top_k = _dedup_preserve_order(retrieved_doc_ids)[:k]
    return 1.0 if any(d in rel_set for d in top_k) else 0.0


def reciprocal_rank(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str]) -> float:
    rel_set = set(relevant_doc_ids)
    deduped = _dedup_preserve_order(retrieved_doc_ids)
    for idx, doc_id in enumerate(deduped, start=1):
        if doc_id in rel_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_doc_ids: Sequence[str], graded_relevance: Dict[str, int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top_k = _dedup_preserve_order(retrieved_doc_ids)[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = graded_relevance.get(doc_id, 0)
        if rel > 0:
            dcg += (2 ** rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted([r for r in graded_relevance.values() if r > 0], reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum((2 ** rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def multi_doc_coverage(retrieved_doc_ids: Sequence[str], required_doc_ids: Sequence[str], k: int) -> Dict[str, float]:
    if k <= 0:
        raise ValueError("k must be positive")
    req_set = set(required_doc_ids)
    if not req_set:
        return {"fraction": 0.0, "complete": 0.0}
    top_k = set(_dedup_preserve_order(retrieved_doc_ids)[:k])
    covered = len(req_set.intersection(top_k))
    frac = covered / len(req_set)
    return {"fraction": frac, "complete": 1.0 if covered == len(req_set) else 0.0}


def compute_latency_stats(latencies_ms: Sequence[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    sorted_vals = sorted(latencies_ms)
    n = len(sorted_vals)
    p50_idx = int(0.50 * (n - 1))
    p95_idx = int(0.95 * (n - 1))
    return {
        "mean_ms": round(sum(sorted_vals) / n, 3),
        "p50_ms": round(sorted_vals[p50_idx], 3),
        "p95_ms": round(sorted_vals[p95_idx], 3),
        "max_ms": round(sorted_vals[-1], 3),
    }


def _normalize_span(text: str) -> str:
    return " ".join(text.lower().split())


def evidence_metrics_at_k(
    retrieved_chunks: Sequence[Dict],
    expected_spans: Sequence[Dict[str, str]],
    k: int,
) -> Dict[str, float]:
    """
    Deterministic passage-level evidence metrics.
    Each item in expected_spans has {'document_id': ..., 'text': ...}.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not expected_spans:
        return {"evidence_recall": 0.0, "evidence_hit_rate": 0.0, "complete_coverage": 0.0}

    top_k = list(retrieved_chunks)[:k]
    covered = 0
    for span in expected_spans:
        req_doc = span.get("document_id")
        req_text = _normalize_span(span.get("text", ""))
        if not req_text:
            continue
        found = False
        for ch in top_k:
            if req_doc and ch.get("document_id") != req_doc:
                continue
            ch_text = _normalize_span(ch.get("original_text") or ch.get("content", ""))
            if req_text in ch_text:
                found = True
                break
        if found:
            covered += 1

    total = len(expected_spans)
    return {
        "evidence_recall": covered / total,
        "evidence_hit_rate": 1.0 if covered > 0 else 0.0,
        "complete_coverage": 1.0 if covered == total else 0.0,
    }
