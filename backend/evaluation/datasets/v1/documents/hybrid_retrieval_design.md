# Hybrid Retrieval Design (RAG-EXP-004)

Experiment ID: RAG-EXP-004.

Dense vector search captures semantic similarity and paraphrases, but often misses exact identifiers, filenames, and rare technical acronyms. Sparse lexical retrieval using BM25 excels at exact keyword matching.

## Fusion Strategy
We combine dense FAISS rankings and sparse BM25 rankings using Reciprocal Rank Fusion (RRF) with k=60. RRF is parameter-free and avoids score calibration issues between cosine similarity and BM25 TF-IDF scores.