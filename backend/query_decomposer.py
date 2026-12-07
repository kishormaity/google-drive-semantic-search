import re
from typing import List


def decompose_query(query: str, max_subqueries: int = 3) -> List[str]:
    """
    Bounded deterministic query decomposition for comparative/multi-entity questions.
    Returns [query] if no clear split is detected.
    """
    q = (query or "").strip()
    if not q:
        return []

    # Pattern: "Compare <topic> in <A> and <B>" or "... between <A> and <B>"
    m = re.search(r"compare\s+(.+?)\s+(?:in|between|described in)\s+(.+?)\s+and\s+(.+?)(?:\?|$)", q, re.IGNORECASE)
    if m:
        topic, entity_a, entity_b = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        subs = [f"{topic} in {entity_a}", f"{topic} in {entity_b}"]
        return subs[:max_subqueries]

    # Pattern: "both <A> and <B>"
    m_both = re.search(r"both\s+(.+?)\s+and\s+(.+?)(?:\?|$)", q, re.IGNORECASE)
    if m_both:
        a, b = m_both.group(1).strip(), m_both.group(2).strip()
        subs = [a, b]
        return subs[:max_subqueries]

    return [q]
