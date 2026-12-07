import re
from typing import Dict, List, Optional, Tuple


def classify_query_intent(query: str, conversation_history: Optional[List[Dict[str, str]]] = None) -> Tuple[str, str]:
    """
    Deterministic query intent classifier.
    Returns (intent, reason).
    """
    q = (query or "").strip()
    q_lower = q.lower()

    # 1. Conversational follow-up (pronoun/reference with history)
    if conversation_history and re.search(r"\b(it|its|they|their|them|that|those|this)\b", q_lower):
        return "CONVERSATIONAL_FOLLOWUP", "Pronoun/reference detected with non-empty conversation history"

    # 2. Exact filename or technical identifier lookup
    if re.search(r"\b[A-Za-z0-9_-]+\.(?:md|txt|pdf|docx|xlsx|pptx)\b", q_lower) or re.search(r"\b[A-Z]{2,}-\d+\b|\b[A-Z]{2,}-[A-Z0-9-]+\b", q):
        return "EXACT_LOOKUP", "Explicit filename or technical identifier detected"

    # 3. Complex multi-document / comparative QA
    if any(kw in q_lower for kw in ["compare ", "comparison", "both ", "summarize the decisions from"]):
        return "COMPLEX_QA", "Comparative or multi-document synthesis keywords detected"

    # 4. Metadata-aware search
    if re.search(r"\b(folder|modified in|from (?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}|plain text|pdf)\b", q_lower):
        return "METADATA_SEARCH", "Explicit folder, date, or file-type constraint detected"

    # 5. Semantic / Factual QA
    if q_lower.startswith(("what ", "which ", "how ", "why ", "who ", "when ")):
        return "FACTUAL_QA", "Interrogative factual question"

    if any(kw in q_lower for kw in ["find ", "search ", "explain ", "discuss"]):
        return "SEMANTIC_SEARCH", "Semantic search phrasing"

    return "UNKNOWN", "Default fallback intent"


def select_retrieval_strategy(intent: str) -> str:
    policy = {
        "EXACT_LOOKUP": "bm25",
        "METADATA_SEARCH": "hybrid_rrf_rerank",
        "SEMANTIC_SEARCH": "hybrid_rrf",
        "FACTUAL_QA": "hybrid_rrf_rerank",
        "COMPLEX_QA": "hybrid_rrf_rerank",
        "CONVERSATIONAL_FOLLOWUP": "hybrid_rrf_rerank",
        "UNKNOWN": "hybrid_rrf_rerank",
    }
    return policy.get(intent, "hybrid_rrf_rerank")
