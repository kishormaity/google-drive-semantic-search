import os
import threading
from typing import List, Optional, Tuple
import requests
from langchain_core.documents import Document

_RERANKER_CACHE = {}
_ONNX_RERANKER_CACHE = {}
_ONNX_RERANKER_LOCK = threading.Lock()


def get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    if model_name not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder
        _RERANKER_CACHE[model_name] = CrossEncoder(model_name)
    return _RERANKER_CACHE[model_name]


def get_onnx_cross_encoder(model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", threads: int = 1):
    key = (model_name, threads)
    if key not in _ONNX_RERANKER_CACHE:
        with _ONNX_RERANKER_LOCK:
            if key not in _ONNX_RERANKER_CACHE:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                _ONNX_RERANKER_CACHE[key] = TextCrossEncoder(model_name=model_name, threads=threads)
    return _ONNX_RERANKER_CACHE[key]


class CrossEncoderReranker:
    """Configurable reranker supporting local cross-encoder, hosted API (Cohere/Jina), or none (RRF fallback)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 10,
    ):
        self.provider = (provider or os.getenv("RERANKER_PROVIDER", "local")).strip().lower()
        self.model_name = model_name or os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.api_key = api_key or os.getenv("RERANKER_API_KEY", "")
        self.timeout = timeout

    def _rerank_hosted(self, query: str, candidates: List[Document], top_k: int) -> List[Tuple[Document, Optional[float]]]:
        if not self.api_key:
            raise ValueError("RERANKER_API_KEY is required when RERANKER_PROVIDER=hosted.")
        texts = [(d.metadata.get("original_text") or d.page_content)[:1500] for d in candidates]
        is_jina = "jina" in self.model_name.lower()
        url = "https://api.jina.ai/v1/rerank" if is_jina else "https://api.cohere.com/v2/rerank"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model_name, "query": query, "documents": texts, "top_n": min(top_k, len(texts))}
        resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return [(candidates[r["index"]], float(r["relevance_score"])) for r in results]

    def rerank(
        self,
        query: str,
        candidates: List[Document],
        top_k: int = 8,
    ) -> Tuple[List[Tuple[Document, Optional[float]]], bool, Optional[str]]:
        """Returns ([(doc, score)], reranked_ok, fallback_reason)."""
        if not candidates:
            return [], True, None
        if self.provider == "none":
            return [(d, None) for d in candidates[:top_k]], False, "reranker_disabled"
        try:
            if self.provider == "onnx":
                threads = int(os.getenv("ONNX_THREADS", "1"))
                batch_size = int(os.getenv("ONNX_RERANK_BATCH_SIZE", "2"))
                onnx_model = self.model_name if "Xenova/" in self.model_name else "Xenova/ms-marco-MiniLM-L-6-v2"
                with _ONNX_RERANKER_LOCK:
                    rr = get_onnx_cross_encoder(onnx_model, threads=threads)
                    texts = [(d.metadata.get("original_text") or d.page_content)[:1500] for d in candidates]
                    scores = list(rr.rerank(query, texts, batch_size=batch_size))
                scored = list(zip(candidates, [float(s) for s in scores]))
                scored.sort(key=lambda x: (-x[1], str(x[0].metadata.get("chunk_id", ""))))
                return scored[:top_k], True, None
            if self.provider == "hosted":
                return self._rerank_hosted(query, candidates, top_k), True, None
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
