import re
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def lexical_tokenize(text: str) -> List[str]:
    """Tokenizes text while preserving filenames, hyphenated IDs, and alphanumeric tokens."""
    if not text:
        return []
    # Match words with internal hyphens/dots/underscores/slashes (e.g. RAG-EXP-004, hybrid_retrieval_design.md)
    tokens = re.findall(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", text.lower())
    # Also split compound tokens on _ and - so sub-parts match too
    expanded = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if part and part != tok:
                    expanded.append(part)
    return expanded


class BM25Retriever:
    """In-memory BM25Okapi retriever built over canonical Document chunks."""

    def __init__(self, documents: List[Document]):
        self.documents = documents
        self.tokenized_corpus = [lexical_tokenize(d.page_content) for d in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if documents else None

    def retrieve(self, query: str, top_k: int = 10, allowed_indices: Optional[set] = None) -> List[Tuple[Document, float]]:
        if not self.bm25 or not query or not query.strip():
            return []
        q_tokens = lexical_tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        scored = []
        for idx, score in enumerate(scores):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            if score > 0.0:
                scored.append((self.documents[idx], float(score)))
        # Fallback for tiny corpora (N <= 2) where BM25Okapi IDF is 0.0
        if not scored and len(self.documents) <= 2:
            q_set = set(q_tokens)
            for idx, doc_toks in enumerate(self.tokenized_corpus):
                if allowed_indices is not None and idx not in allowed_indices:
                    continue
                overlap = len(q_set.intersection(doc_toks))
                if overlap > 0:
                    scored.append((self.documents[idx], float(overlap)))
        scored.sort(key=lambda x: (-x[1], x[0].metadata.get("chunk_id", "")))
        return scored[:top_k]


def find_exact_matches(query: str, documents: List[Document]) -> List[Document]:
    """Deterministic exact filename or technical identifier matching."""
    q_lower = query.lower()
    # Look for explicit filenames (e.g. foo_bar.md) or uppercase-hyphenated IDs (e.g. RAG-EXP-004, BUG-102)
    explicit_ids = re.findall(r"\b[A-Z]{2,}-\d+\b|\b[A-Z]{2,}-[A-Z0-9-]+\b", query)
    explicit_files = re.findall(r"\b[A-Za-z0-9_-]+\.(?:md|txt|pdf|docx|xlsx|pptx)\b", q_lower)
    if not explicit_ids and not explicit_files:
        return []

    matches = []
    for doc in documents:
        fname = (doc.metadata.get("file_name") or "").lower()
        content = doc.page_content or ""
        if any(f == fname for f in explicit_files) or any(eid in content for eid in explicit_ids):
            matches.append(doc)
    return matches
