import re
from typing import Dict, List, Optional

_MONTHS = {
    "january": ("01", "31"), "february": ("02", "28"), "march": ("03", "31"),
    "april": ("04", "30"), "may": ("05", "31"), "june": ("06", "30"),
    "july": ("07", "31"), "august": ("08", "31"), "september": ("09", "30"),
    "october": ("10", "31"), "november": ("11", "30"), "december": ("12", "31"),
}


def rewrite_conversational_query(
    query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    max_turns: int = 2,
) -> Dict:
    """
    Deterministic standalone query rewriter for pronoun-based follow-ups.
    Never invents facts; falls back to original query if no subject is found.
    """
    if not conversation_history:
        return {"original_query": query, "standalone_query": query, "rewritten": False, "reason": "no_history"}

    if not re.search(r"\b(it|its|they|their|them|that|those|this)\b", query.lower()):
        return {"original_query": query, "standalone_query": query, "rewritten": False, "reason": "already_standalone"}

    recent = conversation_history[-(max_turns * 4):]
    subject = ""
    # Prefer the most recent standalone user query as the active topic
    for msg in reversed(recent):
        if msg.get("role") == "user":
            content = (msg.get("content") or "").strip()
            if content and not re.search(r"\b(it|its|they|their|them|that|those|this)\b", content.lower()):
                subject = " ".join(content.split()[:12])
                break
    # Fallback to most recent non-empty turn
    if not subject:
        for msg in reversed(recent):
            content = (msg.get("content") or "").strip()
            if content:
                subject = " ".join(content.split()[:12])
                break

    if not subject:
        return {"original_query": query, "standalone_query": query, "rewritten": False, "reason": "empty_history"}

    standalone = f"{query} (Context: {subject})"
    return {"original_query": query, "standalone_query": standalone, "rewritten": True, "reason": "resolved_from_recent_turn"}


def extract_metadata_filters(query: str, explicit_filters: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """
    Deterministic extraction of folder, mime_type, and month-year date ranges.
    Explicit user-provided filters always take precedence.
    """
    extracted: Dict[str, str] = {}
    q_lower = (query or "").lower()

    # Folder extraction: e.g. "security folder" or "in security"
    m_folder = re.search(r"\b([a-z0-9_-]+)\s+folder\b", q_lower)
    if m_folder:
        extracted["folder"] = m_folder.group(1)

    # MIME type extraction
    if "plain text" in q_lower:
        extracted["mime_type"] = "text/plain"
    elif re.search(r"\bpdf\b", q_lower):
        extracted["mime_type"] = "application/pdf"

    # Month-year extraction: e.g. "November 2026"
    m_date = re.search(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})\b", q_lower)
    if m_date:
        mm, last_day = _MONTHS[m_date.group(1)]
        yyyy = m_date.group(2)
        extracted["modified_from"] = f"{yyyy}-{mm}-01"
        extracted["modified_to"] = f"{yyyy}-{mm}-{last_day}"

    if explicit_filters:
        extracted.update(explicit_filters)
    return extracted
