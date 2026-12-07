# Vector Database Comparison

We evaluated FAISS, Chroma, and Qdrant for personal-scale semantic search.

## FAISS
- Pros: Zero-infrastructure, fast in-memory L2 and inner-product search, free.
- Cons: No native metadata pre-filtering or built-in BM25.

## Qdrant
- Pros: Native payload filtering and sparse+dense hybrid vectors.
- Cons: Requires running a separate service or container.