# Project Beta Technical Report

Project Beta is a legal document assistant. Its retrieval approach combines BM25 lexical search with dense embeddings via RRF, followed by a cross-encoder reranker (ms-marco-MiniLM-L-6-v2) to maximize Precision@3.