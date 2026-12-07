# Embedding Model Experiment (EMB-2026-01)

We compared sentence-transformers/all-MiniLM-L6-v2 (384-d) against BAAI/bge-small-en-v1.5 (384-d) using cosine similarity as the primary similarity metric.

## Findings
all-MiniLM-L6-v2 achieved 14ms mean query encoding latency on CPU, while bge-small-en-v1.5 improved Recall@5 by 6.2% on technical queries.