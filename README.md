# IntelliDocs — Adaptive RAG for Google Drive

IntelliDocs is a full-stack Retrieval-Augmented Generation (RAG) workspace for Google Drive. It combines structure-aware chunking, hybrid dense + BM25 retrieval, Reciprocal Rank Fusion, cross-encoder reranking, adaptive query routing, deterministic document inventory/filename lookup, grounded answer generation with clickable citations, and native SSE streaming.

## System Architecture

```mermaid
flowchart TD
    U[User Browser] -->|OAuth / Bearer Token| API[FastAPI Backend]
    API --> AUTH[HMAC Session & OAuth Verification]
    AUTH -->|Personal Mode| US[(Per-User FAISS & Manifest)]
    AUTH -->|Demo Mode| DS[(Synthetic Demo FAISS)]
    API --> INV{Workspace Intent?}
    INV -->|DOCUMENT_INVENTORY / EXACT_FILENAME| META[Deterministic Metadata Lookup]
    INV -->|RAG Query| RT[Adaptive Query Router]
    RT --> RET[Dense FAISS + Tenant BM25]
    RET --> RRF[Reciprocal Rank Fusion]
    RRF --> RR[Cross-Encoder Reranker]
    RR --> LLM[Grounded LLM + Citation Validation]
    META --> SSE[Native SSE Stream]
    LLM --> SSE
    SSE --> U
```

## Key Features
- **Multi-Tenant Personal Mode**: Physically isolated per-user FAISS indexes, `index_manifest.json`, OAuth tokens, and conversation histories, with fail-closed HMAC-SHA256 session tokens.
- **Hybrid Retrieval & Reranking**: `all-MiniLM-L6-v2` dense search + tenant-isolated `BM25Okapi` sparse search + Reciprocal Rank Fusion + `ms-marco-MiniLM-L-6-v2` cross-encoder reranking.
- **Deterministic Workspace Operations**: Document inventory (`DOCUMENT_INVENTORY`) and exact filename lookup (`EXACT_FILENAME_LOOKUP`) answered directly from verified user metadata without LLM calls.
- **Polished Streaming UI**: Next.js 16 + React 19 + Tailwind CSS 4 + Zustand with batched SSE rendering, document-grouped citations, and Markdown/GFM tables.
- **Synthetic Demo Mode**: Isolated read-only synthetic index with per-session conversation isolation.

## Evaluation Results (Held-Out Test Split, 17 Queries / 20-Document Synthetic Corpus)

| Metric | Baseline (`g0_baseline_test`) | Final Adaptive RAG (`g9_final_adaptive_test`) |
| --- | --- | --- |
| MRR | 0.8222 | **0.8667** |
| Recall@5 | 0.8667 | **0.9333** |
| Hit Rate@5 | 0.8667 | **1.0000** |
| NDCG@5 | 0.8251 | **0.8555** |
| Recall@10 | 0.8667 | **0.9667** |
| p50 Latency | 69.32 ms | 359.70 ms |

> Retrieval quality improved across all ranking metrics on the held-out test split, with CPU cross-encoder reranking trading higher p50 latency (`359.70 ms` vs `69.32 ms`) for better evidence ranking. See [Evaluation Details](docs/EVALUATION.md).

## Local Installation & Modes

### 1. Environment Variables (`backend/.env`)
Copy `backend/.env.example` to `backend/.env`:
- `APP_MODE`: `demo` (synthetic corpus) or `personal` (Google Drive OAuth)
- `SESSION_SECRET`: Strong random secret for HMAC-SHA256 session tokens
- `GROQ_API_KEY` / `GEMINI_API_KEY`: Primary/fallback LLM API keys
- `ENFORCE_AUTH`: Automatically enforced (`true`) in `personal` mode

### 2. Backend Startup
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

### 3. Frontend Startup
```bash
cd frontend
npm install
npm run dev
```

### 4. Personal Google Drive Mode
1. Enable the **Google Drive API** in Google Cloud Console and configure an **OAuth 2.0 Desktop/Loopback** client.
2. Download `credentials.json` to `backend/credentials.json` and add your Google account(s) as **Test Users** on the OAuth consent screen.
3. Set `APP_MODE=personal` in `backend/.env` and sign in at `http://localhost:3000/login`.

## Testing
- **Backend (`.\.venv\Scripts\python.exe -m pytest -q`)**: **63 passed** (multi-tenant isolation, OAuth lifecycle, inventory/identity, retrieval, citation validation, and sync tests using mocked Drive/LLM providers).
- **Frontend (`npm run build`)**: TypeScript check and Next.js production build passed (7/7 static pages).

## Known Limitations
- Installed-app loopback OAuth (`http://localhost:<port>/`) is intended for local development; public multi-user cloud hosting requires a registered web-server OAuth callback URL and rate limiting.
- Google Drive permission revocation is reflected on the next `/api/sync` run rather than in real time.

## Documentation
- [Architecture](docs/ARCHITECTURE.md)
- [Evaluation](docs/EVALUATION.md)
- [Security](docs/SECURITY.md)


## Browser-Based ONNX Inference (Cloud / Low-Memory Mode)

IntelliDocs supports executing both neural models directly inside the user's browser via **Transformers.js 3.7.6** and **ONNX Runtime Web (WASM, `q8` quantization)** inside a dedicated Web Worker:

- **Embedding Model**: `Xenova/all-MiniLM-L6-v2` (384-d, mean pooling, L2 normalized, pinned revision)
- **Cross-Encoder Reranker**: `Xenova/ms-marco-MiniLM-L-6-v2` (paired tokenization, `q8` WASM, pinned revision)
- **Browser-Based Ingestion**: `POST /api/ingest/prepare`, `/api/ingest/vectors`, and `/api/ingest/commit` accept browser-generated 384-d vectors with fingerprint validation and atomic FAISS index publication.
- **Browser-Based Retrieval & SSE Delta Streaming**: `POST /api/chat/prepare` (conversational query rewriting + adaptive routing), `POST /api/chat/retrieve` (FAISS + BM25 + RRF + document-specific metadata filtering), and `POST /api/chat/generate` (validated reranker scores + incremental `{"delta": ...}` SSE streaming).
- **Deterministic Document Inventory**: Count queries (`"How many documents..."`) return exact unique `file_id` counts; listing queries return a structured Markdown table without invoking embeddings, reranking, or LLM generation.
- **Verified Benchmarks & Tests**:
  - Backend `pytest` suite: **83 passed, 0 failed, 0 skipped**
  - Isolated cloud environment (`backend/requirements-cloud.txt`, no `fastembed` / `torch`): **11 passed**
  - Frontend production build (`npm run build`): **passed**
  - Local backend RSS with 2,000 chunks: **188.5 MiB** (browser mode)
- **Production Deployment**:
  - Render Backend (`EMBEDDING_PROVIDER=browser`, `RERANKER_PROVIDER=browser`): `pip install -r backend/requirements-cloud.txt` / `uvicorn backend.api:app --host 0.0.0.0 --port $PORT`
  - Vercel Frontend (`NEXT_PUBLIC_INFERENCE_MODE=browser`, `NEXT_PUBLIC_API_URL=https://intellidocs-backend-waf6.onrender.com`)
- **Known Limitations**: Render free/standard instances use ephemeral disk (indexes/conversations reset on restart without persistent disk); initial browser model download (~25-30 MB) is cached in the browser's Cache API after first load.
