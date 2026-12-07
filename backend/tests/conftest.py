import os
import sys
import hashlib
from typing import List
import pytest
from langchain_core.documents import Document

# Ensure backend/ is importable
BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)


class DeterministicFakeEmbeddings:
    """Lightweight deterministic embeddings for offline FAISS tests."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[: self.dim]]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def __call__(self, text: str) -> List[float]:
        return self._embed(text)


@pytest.fixture
def fake_embeddings():
    return DeterministicFakeEmbeddings(dim=16)


@pytest.fixture
def synthetic_chunks():
    """Two chunks from file_1 (same file_id, distinct chunk_id) + one from file_2."""
    return [
        Document(
            page_content="Alice worked as a Senior ML Engineer at Acme Corp in 2023.",
            metadata={"file_id": "file_1", "file_name": "alice_resume.pdf", "chunk_id": 0, "source_url": "https://drive.google.com/file/d/file_1/view"},
        ),
        Document(
            page_content="Alice published research on Hybrid RAG and Cross-Encoder Reranking.",
            metadata={"file_id": "file_1", "file_name": "alice_resume.pdf", "chunk_id": 1, "source_url": "https://drive.google.com/file/d/file_1/view"},
        ),
        Document(
            page_content="Bob is a Backend Engineer specializing in FastAPI and PostgreSQL.",
            metadata={"file_id": "file_2", "file_name": "bob_resume.pdf", "chunk_id": 0, "source_url": "https://drive.google.com/file/d/file_2/view"},
        ),
    ]
