import math
import os
import time
from typing import List, Optional
import requests
from langchain_core.embeddings import Embeddings


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


class GeminiEmbeddings(Embeddings):
    """Hosted Gemini embeddings via REST API with taskType, MRL dimensions, L2 normalization, and retries."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        timeout: int = 15,
        max_retries: int = 2,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        self.model = model
        self.dimensions = dimensions
        self.timeout = timeout
        self.max_retries = max_retries

    def _embed_one(self, text: str, task_type: str) -> List[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError(f"Cannot embed empty text (model={self.model}, task={task_type}).")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent?key={self.api_key}"
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": cleaned}]},
            "taskType": task_type,
            "outputDimensionality": self.dimensions,
        }
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    err_status = ""
                    err_msg = resp.text[:300]
                    try:
                        err_obj = resp.json().get("error", {})
                        err_status = err_obj.get("status", "")
                        err_msg = err_obj.get("message", err_msg)
                    except Exception:
                        pass
                    err_msg = err_msg.replace(self.api_key, "***") if self.api_key else err_msg
                    raise RuntimeError(
                        f"Gemini embedding HTTP {resp.status_code} ({err_status}) "
                        f"[model={self.model}, task={task_type}, dims={self.dimensions}, chars={len(cleaned)}]: {err_msg}"
                    )
                values = resp.json()["embedding"]["values"]
                if len(values) != self.dimensions:
                    raise ValueError(f"Expected {self.dimensions} dimensions, got {len(values)}.")
                return _l2_normalize([float(v) for v in values])
            except RuntimeError:
                raise
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        safe_err = str(last_err).replace(self.api_key, "***") if self.api_key else str(last_err)
        raise RuntimeError(f"Gemini embedding failed: {safe_err}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t, "RETRIEVAL_DOCUMENT") for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_one(text, "RETRIEVAL_QUERY")


def get_embeddings() -> Embeddings:
    """Factory returning local HuggingFaceEmbeddings or hosted GeminiEmbeddings."""
    provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    if provider == "gemini":
        model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
        dims = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
        return GeminiEmbeddings(model=model, dimensions=dims)
    if provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings
        model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        return HuggingFaceEmbeddings(model_name=model)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {provider}")
