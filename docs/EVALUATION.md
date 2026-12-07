# IntelliDocs Evaluation Summary

## Methodology
- **Synthetic Corpus**: 14 controlled technical/evaluation documents (`backend/evaluation/corpus/`).
- **Query Split**: 42-query golden dataset split into dev and held-out test sets (`backend/evaluation/datasets/`).
- **Saved Artifacts**: `backend/artifacts/evaluation/` (historical metrics preserved unmodified).

## Key Findings & Trade-offs
- Structure-aware chunking (192 tokens, 48-token overlap, contextual enrichment) paired with Hybrid RRF + Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`) outperformed legacy 800-character dense-only retrieval on Recall@5, MRR, and NDCG@5.
- **Trade-off**: CPU cross-encoder reranking adds ~80 ms latency per query.
- **Limitations**: Small synthetic corpus (14 docs / 42 queries); retrieval metrics measure passage ranking rather than end-to-end factual entailment.
