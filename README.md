# IntelliDocs — Adaptive RAG for Google Drive

[![Live Application (Preview)](https://img.shields.io/badge/Live_Application-Preview-2563EB?style=flat-square)](https://intellidocs-nu.vercel.app)

**Live Application (Preview):** https://intellidocs-nu.vercel.app  
*(Note: The live deployment is currently in preview pending final production verification and Google Safe Browsing security review.)*

IntelliDocs is a full-stack, multi-tenant Retrieval-Augmented Generation (RAG) workspace for Google Drive. It executes both neural embedding and cross-encoder reranking directly inside the user's browser via **WebAssembly (WASM) ONNX inference**, keeping server memory usage low (**188.5 MiB RSS** at 2,000 chunks) while preserving hybrid dense + BM25 retrieval, Reciprocal Rank Fusion (RRF), adaptive query routing, and grounded SSE streaming.

---

## Key Engineering Achievement: Browser-Based ONNX Inference

Running neural embedding and cross-encoder models on a 512 MiB cloud backend causes out-of-memory (OOM) crashes or high cold-start latency. IntelliDocs moves both neural models to a dedicated **Web Worker** in the Next.js frontend using **Transformers.js 3.7.6** and **ONNX Runtime Web** (`q8` quantization, WASM backend):

- **Embedding Model**: `Xenova/all-MiniLM-L6-v2` (384-d, mean pooling, L2-normalized, pinned revision)
- **Cross-Encoder Reranker**: `Xenova/ms-marco-MiniLM-L-6-v2` (paired tokenization, `q8` WASM, pinned revision)
- **Zero Server-Side Neural Dependencies**: `backend/requirements-cloud.txt` omits `fastembed`, `onnxruntime`, `torch`, and `sentence-transformers`.
- **Fingerprint & Transaction Integrity**: Every ingestion and retrieval transaction validates model fingerprints (`BROWSER_EMBEDDING_FINGERPRINT`, `BROWSER_RERANKER_FINGERPRINT`) and vector L2 norms server-side before atomic FAISS index publication.

---

## System Architecture

```mermaid
flowchart TD
    U["User Browser (Next.js 16 + Web Worker)"] -->|OAuth 2.0 / Bearer Token| API["FastAPI Backend"]
    U -->|"WASM q8 Embeddings & Reranking"| U
    API --> AUTH["HMAC-SHA256 Session & Tenant Isolation"]
    AUTH --> ROUTER{"Deterministic Intent Router"}
    ROUTER -->|"Greeting"| GREET["Deterministic Greeting (No LLM/RAG)"]
    ROUTER -->|"Document Inventory"| INV["Metadata Count / Table (No LLM/RAG)"]
    ROUTER -->|"RAG Query"| RW["Conversational Rewriter + Adaptive Router"]
    RW --> RET["FAISS Dense + Tenant BM25 + Doc Hint Filter"]
    RET --> RRF["Reciprocal Rank Fusion (RRF)"]
    RRF -->|"Authorized Candidates"| U
    U -->|"Validated Cross-Encoder Scores"| GEN["Grounded LLM + SSE Delta Stream"]
    GREET --> SSE["Incremental SSE Stream"]
    INV --> SSE
    GEN --> SSE
    SSE --> U
```

---

## Core Capabilities

- **Browser-Based Document Ingestion**: Transactional `/api/ingest/prepare`, `/api/ingest/vectors`, and `/api/ingest/commit` endpoints accept browser-generated 384-d embeddings with atomic FAISS index publication and `index_manifest.json` fingerprint tracking.
- **Hybrid Retrieval & RRF**: Combines FAISS dense vector search with tenant-isolated `BM25Okapi` sparse retrieval and Reciprocal Rank Fusion (`k=60`).
- **Document-Specific Metadata Filtering**: Queries targeting a specific document (e.g., `"my resume"` or an explicit filename) filter dense and sparse candidates by `file_name` before RRF and reranking, abstaining cleanly when the requested document is absent.
- **Adaptive Query Routing & Conversational Rewriting**: Evaluates standalone greetings and inventory requests deterministically before conversational rewriting; rewrites genuine pronoun-based follow-up queries using recent conversation history.
- **Deterministic Document Inventory**: Count queries return exact unique Drive `file_id` counts; listing queries return structured Markdown tables without invoking embeddings, reranking, or LLM generation.
- **SSE Delta Streaming**: `POST /api/chat/generate` streams incremental `{"delta": ...}` chunks, reducing streaming payload overhead compared to cumulative text transmission.
- **Multi-Tenant Security**: Physically isolated per-user FAISS indexes, OAuth tokens, and conversation histories, with fail-closed HMAC-SHA256 session tokens and XSS-escaped OAuth callbacks.

---

## Evaluation & Verification Results

### Retrieval Evaluation (Held-Out Test Split, 17 Queries / 20-Document Synthetic Corpus)

| Metric | Baseline (`g0_baseline_test`) | Adaptive RAG (`g9_final_adaptive_test`) |
| --- | --- | --- |
| MRR | 0.8222 | **0.8667** |
| Recall@5 | 0.8667 | **0.9333** |
| Hit Rate@5 | 0.8667 | **1.0000** |
| NDCG@5 | 0.8251 | **0.8555** |
| Recall@10 | 0.8667 | **0.9667** |
| p50 Latency | 69.32 ms | 359.70 ms |

### Latest Automated Verification
- **Backend `pytest` Suite**: **83 passed, 0 failed, 0 skipped**
- **Optimized Cloud Environment** (`backend/requirements-cloud.txt`, no `fastembed` / `torch`): **11 passed**
- **Frontend Production Build** (`npm run build` — Next.js 16.2.10 + TypeScript): **passed**
- **Local Backend Memory (Browser Mode, 2,000 chunks)**: **188.5 MiB RSS**

---

## Local Setup & Production Deployment

### 1. Backend (`backend/.env`)
Configure `backend/.env` with:
- `APP_MODE=personal` (or `demo`)
- `EMBEDDING_PROVIDER=browser`
- `RERANKER_PROVIDER=browser`
- `SESSION_SECRET`, `GROQ_API_KEY`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-cloud.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (`frontend/.env.local`)
```bash
cd frontend
npm install
# Set NEXT_PUBLIC_INFERENCE_MODE=browser and NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
npm run dev
```

### 3. Production Deployment
- **Render Backend**: Build `pip install -r backend/requirements-cloud.txt`, Start `uvicorn backend.api:app --host 0.0.0.0 --port $PORT`, with `EMBEDDING_PROVIDER=browser` and `RERANKER_PROVIDER=browser`.
- **Vercel Frontend**: `NEXT_PUBLIC_INFERENCE_MODE=browser` and `NEXT_PUBLIC_API_URL=https://intellidocs-backend-waf6.onrender.com`.

### Known Limitations
- Render free/standard instances use an ephemeral filesystem; user indexes and conversation histories reset on container restart unless backed by persistent disk.
- Initial browser model download (~25–30 MB) occurs on first use and is cached by the browser's Cache API thereafter.
