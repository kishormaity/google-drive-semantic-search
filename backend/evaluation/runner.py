import argparse
import json
import os
import time
from typing import Dict, List
from evaluation.dataset import load_dataset
from evaluation.index_builder import build_or_load_eval_index
from evaluation.metrics import (
    compute_latency_stats,
    hit_rate_at_k,
    multi_doc_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evaluation.reporting import write_evaluation_artifacts
from evaluation.retriever_adapter import retrieve_for_evaluation


def run_evaluation(
    config_path: str,
    split: str = "all",
    output_dir: str = "artifacts/evaluation/baseline_v1",
    index_dir: str = "artifacts/evaluation/indexes/baseline",
    rebuild_index: bool = False,
    smoke_test: bool = False,
) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(backend_dir, "evaluation", "datasets", config["dataset_version"])
    manifest, queries, judgments = load_dataset(dataset_dir, split=split)

    vs, index_stats = build_or_load_eval_index(
        dataset_dir=dataset_dir,
        manifest=manifest,
        index_dir=index_dir,
        embedding_model=config["embedding_model"],
        chunking_strategy=config.get("chunking_strategy", "recursive_char"),
        chunk_size=config.get("chunk_size", 800),
        chunk_overlap=config.get("chunk_overlap", 300),
        max_tokens=config.get("max_tokens", 192),
        overlap_tokens=config.get("overlap_tokens", 48),
        contextual_enrichment=config.get("contextual_enrichment", False),
        rebuild=rebuild_index,
        use_fake_embeddings=smoke_test,
    )

    retrieval_mode = config.get("retrieval_mode", "legacy_dense")
    bm25_retriever = None
    if retrieval_mode in ("bm25", "hybrid_rrf", "hybrid_rrf_rerank", "adaptive"):
        from sparse_retriever import BM25Retriever
        all_docs = list(vs.docstore._dict.values()) if hasattr(vs, "docstore") else []
        bm25_retriever = BM25Retriever(all_docs)

    # Warm-up
    for q in queries[: config.get("warmup_queries", 2)]:
        retrieve_for_evaluation(vs, q.query_id, q.query, config["retrieval_count"], config["max_context_length"], retrieval_mode=retrieval_mode, bm25_retriever=bm25_retriever)

    k_values = config.get("k_values", [1, 3, 5, 10])
    per_query_results: List[Dict] = []
    failures: List[Dict] = []
    answerable_latencies: List[float] = []
    cat_buckets: Dict[str, List[Dict]] = {}
    multi_doc_rows: List[Dict] = []

    for q in queries:
        t0 = time.perf_counter()
        chunks = retrieve_for_evaluation(vs, q.query_id, q.query, config["retrieval_count"], config["max_context_length"], retrieval_mode=retrieval_mode, bm25_retriever=bm25_retriever)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        retrieved_doc_ids = [c.document_id for c in chunks]
        q_judgments = judgments.get(q.query_id, {})

        row = {
            "query_id": q.query_id,
            "category": q.category,
            "split": q.split,
            "answerable": q.answerable,
            "query": q.query,
            "expected_document_ids": q.relevant_document_ids,
            "retrieved_document_ids": retrieved_doc_ids,
            "latency_ms": round(latency_ms, 3),
            "metrics": {},
        }

        if q.answerable:
            answerable_latencies.append(latency_ms)
            mrr_val = reciprocal_rank(retrieved_doc_ids, q.relevant_document_ids)
            row["metrics"]["mrr"] = round(mrr_val, 4)
            for k in k_values:
                row["metrics"][f"precision@{k}"] = round(precision_at_k(retrieved_doc_ids, q.relevant_document_ids, k), 4)
                row["metrics"][f"recall@{k}"] = round(recall_at_k(retrieved_doc_ids, q.relevant_document_ids, k), 4)
                row["metrics"][f"hit_rate@{k}"] = round(hit_rate_at_k(retrieved_doc_ids, q.relevant_document_ids, k), 4)
                row["metrics"][f"ndcg@{k}"] = round(ndcg_at_k(retrieved_doc_ids, q_judgments, k), 4)

            if q.category == "multi_doc":
                cov = multi_doc_coverage(retrieved_doc_ids, q.relevant_document_ids, 5)
                row["metrics"]["multi_doc_fraction@5"] = round(cov["fraction"], 4)
                row["metrics"]["multi_doc_complete@5"] = cov["complete"]
                multi_doc_rows.append(cov)

            if row["metrics"].get("recall@5", 0.0) < 1.0:
                failures.append({
                    "query_id": q.query_id,
                    "category": q.category,
                    "query": q.query,
                    "expected_document_ids": q.relevant_document_ids,
                    "retrieved_document_ids": retrieved_doc_ids[:5],
                    "recall@5": row["metrics"].get("recall@5", 0.0),
                })

            cat_buckets.setdefault(q.category, []).append(row)

        per_query_results.append(row)

    answerable_rows = [r for r in per_query_results if r["answerable"]]
    n_ans = len(answerable_rows) or 1
    overall_metrics = {
        "mrr": round(sum(r["metrics"]["mrr"] for r in answerable_rows) / n_ans, 4),
    }
    for k in k_values:
        for m in ["precision", "recall", "hit_rate", "ndcg"]:
            key = f"{m}@{k}"
            overall_metrics[key] = round(sum(r["metrics"][key] for r in answerable_rows) / n_ans, 4)

    category_metrics = {}
    for cat, rows in cat_buckets.items():
        nc = len(rows)
        category_metrics[cat] = {
            "query_count": nc,
            "recall@5": round(sum(r["metrics"]["recall@5"] for r in rows) / nc, 4),
            "mrr": round(sum(r["metrics"]["mrr"] for r in rows) / nc, 4),
            "ndcg@5": round(sum(r["metrics"]["ndcg@5"] for r in rows) / nc, 4),
            "mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / nc, 3),
        }

    summary = {
        "split": split,
        "total_queries": len(queries),
        "answerable_queries": len(answerable_rows),
        "unanswerable_queries": len(queries) - len(answerable_rows),
        "overall_metrics": overall_metrics,
        "multi_doc_metrics": {
            "mean_fraction@5": round(sum(m["fraction"] for m in multi_doc_rows) / (len(multi_doc_rows) or 1), 4),
            "complete_coverage_rate@5": round(sum(m["complete"] for m in multi_doc_rows) / (len(multi_doc_rows) or 1), 4),
        },
        "latency_stats": compute_latency_stats(answerable_latencies),
    }

    write_evaluation_artifacts(output_dir, config, index_stats, summary, per_query_results, category_metrics, failures)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG retrieval evaluation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="all", choices=["dev", "test", "all"])
    parser.add_argument("--output-dir", default="artifacts/evaluation/baseline_v1")
    parser.add_argument("--index-dir", default="artifacts/evaluation/indexes/baseline")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    res = run_evaluation(args.config, args.split, args.output_dir, args.index_dir, args.rebuild_index, args.smoke_test)
    print(json.dumps(res, indent=2))
