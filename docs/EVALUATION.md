# IntelliDocs Evaluation Summary

## Methodology
- **Synthetic Corpus**: **20** controlled technical/evaluation documents (`backend/evaluation/datasets/v1/documents/`).
- **Query Split**: **42** golden queries (`backend/evaluation/datasets/v1/queries.jsonl`), split into dev (`25` queries) and held-out test (`17` queries: `15` answerable, `2` unanswerable).
- **Saved Artifacts**: `backend/artifacts/evaluation/` (historical metrics preserved unmodified).

## Comparable Held-Out Test Split (`split: "test"`, 17 queries)

| Metric | Baseline (`g0_baseline_test`) | Final Adaptive RAG (`g9_final_adaptive_test`) |
| --- | --- | --- |
| MRR | 0.8222 | **0.8667** |
| Recall@5 | 0.8667 | **0.9333** |
| Hit Rate@5 | 0.8667 | **1.0000** |
| NDCG@5 | 0.8251 | **0.8555** |
| Recall@10 | 0.8667 | **0.9667** |
| Mean Latency | 71.24 ms | 893.36 ms |
| p50 Latency | 69.32 ms | 359.70 ms |

## Trade-offs & Limitations
- Structure-aware chunking (192 tokens, 48-token overlap, contextual enrichment) + Hybrid RRF + Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`) improved Recall@5, Hit Rate@5, MRR, NDCG@5, and Recall@10 on the held-out test split.
- **Latency trade-off**: CPU cross-encoder reranking increases p50 retrieval latency from `69.32 ms` to `359.70 ms` (with a `9348.21 ms` cold-start outlier in `g9_final_adaptive_test`).
- **Limitations**: Small synthetic corpus (20 docs / 42 queries); retrieval metrics measure passage ranking rather than end-to-end factual entailment.
