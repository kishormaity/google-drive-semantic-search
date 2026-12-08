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
    """Factory returning local, gemini, voyage, onnx, or browser placeholder embeddings."""
    provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    if provider == "browser":
        from ingest_manager import _PlaceholderEmbeddings
        return _PlaceholderEmbeddings()
    if provider == "onnx":
        model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        dims = int(os.getenv("EMBEDDING_DIMENSIONS", "384"))
        threads = int(os.getenv("ONNX_THREADS", "1"))
        batch_size = int(os.getenv("ONNX_EMBED_BATCH_SIZE", "2"))
        return FastEmbedEmbeddings(model=model, dimensions=dims, threads=threads, batch_size=batch_size)
    if provider == "voyage":
        model = os.getenv("EMBEDDING_MODEL", "voyage-4-lite")
        dims = int(os.getenv("EMBEDDING_DIMENSIONS", "512"))
        return VoyageEmbeddings(model=model, dimensions=dims)
    if provider == "gemini":
        model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
        dims = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
        return GeminiEmbeddings(model=model, dimensions=dims)
    if provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings
        model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        return HuggingFaceEmbeddings(model_name=model)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {provider}")


class VoyageEmbeddings(Embeddings):
    """Hosted Voyage AI embeddings via REST API with batching, input_type, output_dimension, and L2 normalization."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "voyage-4-lite",
        dimensions: int = 512,
        timeout: int = 20,
        max_retries: int = 2,
        batch_size: int = 32,
    ):
        self.api_key = api_key or os.getenv("VOYAGE_API_KEY", "")
        if not self.api_key:
            raise ValueError("VOYAGE_API_KEY is required when EMBEDDING_PROVIDER=voyage.")
        self.model = model
        self.dimensions = dimensions
        self.timeout = timeout
        self.max_retries = max_retries
        self.batch_size = batch_size

    def _embed_batch(self, texts: List[str], input_type: str) -> List[List[float]]:
        cleaned = [(t or "").strip() for t in texts]
        if any(not c for c in cleaned):
            raise ValueError(f"Cannot embed empty text (model={self.model}, input_type={input_type}).")
        url = "https://api.voyageai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "input": cleaned,
            "model": self.model,
            "input_type": input_type,
            "output_dimension": self.dimensions,
            "output_dtype": "float",
        }
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    err_msg = resp.text[:300]
                    try:
                        err_msg = resp.json().get("detail", err_msg)
                    except Exception:
                        pass
                    err_msg = str(err_msg).replace(self.api_key, "***")
                    raise RuntimeError(
                        f"Voyage embedding HTTP {resp.status_code} "
                        f"[model={self.model}, input_type={input_type}, dims={self.dimensions}]: {err_msg}"
                    )
                data = resp.json().get("data", [])
                if len(data) != len(cleaned):
                    raise ValueError(f"Expected {len(cleaned)} embeddings, got {len(data)}.")
                data.sort(key=lambda item: item.get("index", 0))
                out: List[List[float]] = []
                for item in data:
                    vec = [float(v) for v in item["embedding"]]
                    if len(vec) != self.dimensions:
                        raise ValueError(f"Expected {self.dimensions} dimensions, got {len(vec)}.")
                    if not all(math.isfinite(v) for v in vec):
                        raise ValueError("Non-finite value in Voyage embedding vector.")
                    out.append(_l2_normalize(vec))
                return out
            except RuntimeError:
                raise
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        safe_err = str(last_err).replace(self.api_key, "***") if self.api_key else str(last_err)
        raise RuntimeError(f"Voyage embedding failed: {safe_err}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        results: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            results.extend(self._embed_batch(texts[i:i + self.batch_size], "document"))
        return results

    def embed_query(self, text: str) -> List[float]:
        return self._embed_batch([text], "query")[0]


_ONNX_EMB_LOCK = None
_ONNX_EMB_CACHE = {}


def _get_onnx_lock():
    global _ONNX_EMB_LOCK
    if _ONNX_EMB_LOCK is None:
        import threading
        _ONNX_EMB_LOCK = threading.Lock()
    return _ONNX_EMB_LOCK


class FastEmbedEmbeddings(Embeddings):
    """Thread-safe, single-process ONNX embeddings via FastEmbed (no PyTorch/Transformers)."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimensions: int = 384,
        threads: int = 1,
        batch_size: int = 8,
    ):
        self.model = model
        self.dimensions = dimensions
        self.threads = threads
        self.batch_size = batch_size

    def _get_model(self):
        key = (self.model, self.threads)
        if key not in _ONNX_EMB_CACHE:
            with _get_onnx_lock():
                if key not in _ONNX_EMB_CACHE:
                    from fastembed import TextEmbedding
                    _ONNX_EMB_CACHE[key] = TextEmbedding(model_name=self.model, threads=self.threads)
        return _ONNX_EMB_CACHE[key]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        out: List[List[float]] = []
        with _get_onnx_lock():
            for vec in model.embed(texts, batch_size=self.batch_size):
                fvec = [float(v) for v in vec]
                if len(fvec) != self.dimensions:
                    raise ValueError(f"Expected {self.dimensions} dimensions, got {len(fvec)}.")
                if not all(math.isfinite(v) for v in fvec):
                    raise ValueError("Non-finite value in ONNX embedding vector.")
                out.append(_l2_normalize(fvec))
        return out

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]
