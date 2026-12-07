from typing import List, Optional, Tuple
from langchain_core.documents import Document

_RERANKER_CACHE = {}


def get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    if model_name not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder
        _RERANKER_CACHE[model_name] = CrossEncoder(model_name)
    return _RERANKER_CACHE[model_name]


class CrossEncoderReranker:
    """Lazy-initialized local cross-encoder reranker with graceful fallback."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: List[Document],
        top_k: int = 8,
    ) -> Tuple[List[Tuple[Document, Optional[float]]], bool, Optional[str]]:
        """Returns ([(doc, score)], reranked_ok, fallback_reason)."""
        if not candidates:
            return [], True, None
        try:
            model = get_cross_encoder(self.model_name)
            pairs = [
                (query, (d.metadata.get("original_text") or d.page_content)[:1500])
                for d in candidates
            ]
            scores = model.predict(pairs)
            scored = list(zip(candidates, [float(s) for s in scores]))
            scored.sort(key=lambda x: (-x[1], str(x[0].metadata.get("chunk_id", ""))))
            return scored[:top_k], True, None
        except Exception as e:
            return [(d, None) for d in candidates[:top_k]], False, str(e)
