# RAG Architecture Overview

Retrieval-Augmented Generation (RAG) combines non-parametric document retrieval with parametric language model generation. In our synthetic architecture, documents are split into chunks of 800 characters with a chunk overlap of 300 characters using RecursiveCharacterTextSplitter.

## Core Pipeline
1. Ingestion: Documents are parsed and normalized.
2. Indexing: Dense embeddings are generated using all-MiniLM-L6-v2 (384 dimensions) and stored in FAISS.
3. Retrieval: Top-k candidate chunks are retrieved and deduplicated.
4. Generation: The LLM synthesizes a grounded answer from the retrieved context.