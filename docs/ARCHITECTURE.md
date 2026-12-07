# IntelliDocs Architecture

## Document Ingestion Pipeline (Personal Mode)
Google OAuth (loopback) -> Google Drive API -> Document loading -> Text extraction -> Metadata enrichment -> Structure-aware chunking (`chunking.py`: 192 tokens, 48-token overlap, `contextual_enrichment=True`) -> Embedding generation (`sentence-transformers/all-MiniLM-L6-v2`) -> User-specific FAISS persistence (`backend/user_data/<user_id>/faiss_index`) -> Incremental manifest (`index_manifest.json`) -> Lazy per-tenant BM25 cache (`_BM25_CACHE`).

## Query Pipeline
Authenticated request (`verify_session_access`) -> Deterministic workspace intent check (`DOCUMENT_INVENTORY` / `EXACT_FILENAME_LOOKUP` bypasses LLM) -> Adaptive query routing (`query_router.py`) -> Conversational query rewriting (`query_transformer.py`, when history exists) -> Metadata filtering (`metadata_filters.py`) -> Dense + BM25 sparse retrieval -> Reciprocal Rank Fusion (`rank_fusion.py`) -> Cross-encoder reranking (`reranker.py`: `ms-marco-MiniLM-L-6-v2`) -> Context construction (`context_builder.py`) -> Grounded LLM generation (`query_engine.py`: Groq primary / Gemini fallback) -> Citation validation (`citation_validator.py`) -> Native SSE streaming.
