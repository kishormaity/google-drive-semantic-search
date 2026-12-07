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

## Local Installation

### Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# Configure backend/.env (see .env.example)
uvicorn api:app --host 127.0.0.1 --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Testing
```bash
cd backend
.venv\Scripts\python.exe -m pytest -q
```
```bash
cd frontend
npm run build
```

## Documentation
- [Architecture](docs/ARCHITECTURE.md)
- [Evaluation](docs/EVALUATION.md)
- [Security](docs/SECURITY.md)
