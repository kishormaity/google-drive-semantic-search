from typing import Dict, List, Optional
from langchain_core.documents import Document


def validate_filters(filters: Optional[Dict[str, str]]) -> Dict[str, str]:
    if not filters:
        return {}
    allowed = {"folder", "file_name", "mime_type", "file_id", "modified_from", "modified_to"}
    cleaned = {}
    for k, v in filters.items():
        if k not in allowed:
            raise ValueError(f"Unsupported filter field: {k}")
        if v is not None and str(v).strip():
            cleaned[k] = str(v).strip()
    if "modified_from" in cleaned and "modified_to" in cleaned:
        if cleaned["modified_from"] > cleaned["modified_to"]:
            raise ValueError("modified_from cannot be after modified_to")
    return cleaned


def matches_filters(doc: Document, filters: Dict[str, str]) -> bool:
    if not filters:
        return True
    meta = doc.metadata if hasattr(doc, "metadata") and isinstance(doc.metadata, dict) else {}
    if "folder" in filters:
        doc_folder = (meta.get("folder") or meta.get("folder_path") or "").lower()
        if doc_folder != filters["folder"].lower():
            return False
    if "file_name" in filters:
        if (meta.get("file_name") or "").lower() != filters["file_name"].lower():
            return False
    if "file_id" in filters:
        if meta.get("file_id") != filters["file_id"]:
            return False
    if "mime_type" in filters:
        if (meta.get("file_type") or meta.get("mime_type") or "") != filters["mime_type"]:
            return False
    mtime = meta.get("modified_time", "")
    if "modified_from" in filters:
        if not mtime or mtime[:10] < filters["modified_from"][:10]:
            return False
    if "modified_to" in filters:
        if not mtime or mtime[:10] > filters["modified_to"][:10]:
            return False
    return True


def filter_documents(documents: List[Document], filters: Optional[Dict[str, str]]) -> List[Document]:
    cleaned = validate_filters(filters)
    if not cleaned:
        return documents
    return [d for d in documents if matches_filters(d, cleaned)]
