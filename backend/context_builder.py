import re
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~4 chars per token)."""
    return max(1, len(text) // 4) if text else 0


def build_context_and_registry(
    docs: List[Document],
    max_context_tokens: int = 3000,
) -> Tuple[List[Dict], Dict]:
    """
    Selects deduplicated original_text passages within token budget and builds
    a deterministic source registry for inline [1], [2] citations.
    """
    registry: List[Dict] = []
    seen_chunks = set()
    used_tokens = 0
    truncated = False

    for doc in docs:
        meta = doc.metadata if hasattr(doc, "metadata") and isinstance(doc.metadata, dict) else {}
        cid = str(meta.get("chunk_id") or f"{meta.get('file_id', 'unk')}:{hash(doc.page_content)}")
        if cid in seen_chunks:
            continue
        seen_chunks.add(cid)

        orig_text = (meta.get("original_text") or doc.page_content or "").strip()
        if not orig_text:
            continue

        toks = estimate_tokens(orig_text)
        if used_tokens + toks > max_context_tokens:
            if not registry:
                # Keep at least one trimmed passage
                char_limit = max(200, max_context_tokens * 4)
                orig_text = orig_text[:char_limit]
                toks = estimate_tokens(orig_text)
                truncated = True
            else:
                truncated = True
                break

        used_tokens += toks
        registry.append({
            "citation_id": len(registry) + 1,
            "file_id": meta.get("file_id", "unknown"),
            "file_name": meta.get("file_name") or meta.get("title", "Unknown Document"),
            "chunk_id": cid,
            "section_title": meta.get("section_title", ""),
            "page_number": meta.get("page_number"),
            "source_url": meta.get("source_url") or None,
            "evidence_text": orig_text,
        })

    return registry, {"context_tokens": used_tokens, "truncated": truncated}


def assess_evidence_sufficiency(registry: List[Dict]) -> Tuple[bool, str]:
    """Deterministic evidence sufficiency check."""
    if not registry:
        return False, "no_retrieved_evidence"
    return True, "sufficient"


def validate_citations(response_text: str, registry: List[Dict]) -> Dict:
    """Validates inline [n] citations against the server-provided source registry."""
    valid_ids = {item["citation_id"] for item in registry}
    normalized = re.sub(r"【(\d+)】", r"[\1]", response_text or "")
    cited_raw = re.findall(r"\[(\d+)\]", normalized)
    cited_ids = [int(x) for x in cited_raw]
    unique_cited = list(dict.fromkeys(cited_ids))
    invalid_ids = [cid for cid in unique_cited if cid not in valid_ids]
    valid_cited = [cid for cid in unique_cited if cid in valid_ids]

    validity = (len(valid_cited) / len(unique_cited)) if unique_cited else 1.0
    return {
        "cited_ids": unique_cited,
        "valid_cited_ids": valid_cited,
        "invalid_cited_ids": invalid_ids,
        "citation_validity": round(validity, 4),
        "has_citations": len(unique_cited) > 0,
    }
