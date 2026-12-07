import hashlib
import os
import re
from typing import Dict, List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_TOKENIZER_CACHE = {}


def get_tokenizer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    if os.getenv("EMBEDDING_PROVIDER", "local").strip().lower() != "local":
        return None
    if model_name not in _TOKENIZER_CACHE:
        try:
            from transformers import AutoTokenizer
            _TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained(model_name)
        except ImportError:
            return None
    return _TOKENIZER_CACHE[model_name]


def count_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer.encode(text, add_special_tokens=False))


def make_chunk_id(file_id: str, config_hash: str, chunk_index: int, content_sha256: str) -> str:
    raw = f"{file_id}:{config_hash}:{chunk_index}:{content_sha256}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def enrich_retrieval_text(
    original_text: str,
    file_name: Optional[str] = None,
    section_title: Optional[str] = None,
    folder_path: Optional[str] = None,
) -> str:
    parts = []
    if file_name:
        parts.append(f"Document: {file_name}")
    if folder_path:
        parts.append(f"Folder: {folder_path}")
    if section_title:
        parts.append(f"Section: {section_title}")
    if not parts:
        return original_text
    prefix = "[" + " | ".join(parts) + "]\n"
    return prefix + original_text


def _split_markdown_sections(text: str) -> List[Dict[str, str]]:
    lines = text.splitlines(keepends=True)
    sections: List[Dict[str, str]] = []
    current_title = ""
    current_buf: List[str] = []
    heading_re = re.compile(r"^(#{1,4})\s+(.+)$")

    for line in lines:
        m = heading_re.match(line.strip())
        if m:
            if current_buf:
                body = "".join(current_buf).strip()
                if body:
                    sections.append({"section_title": current_title, "text": body})
            current_title = m.group(2).strip()
            current_buf = [line]
        else:
            current_buf.append(line)

    if current_buf:
        body = "".join(current_buf).strip()
        if body:
            sections.append({"section_title": current_title, "text": body})
    return sections or [{"section_title": "", "text": text.strip()}]


def chunk_documents(
    documents: List[Document],
    strategy: str = "recursive_char",
    chunk_size: int = 800,
    chunk_overlap: int = 300,
    max_tokens: int = 192,
    overlap_tokens: int = 48,
    contextual_enrichment: bool = False,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    use_tokenizer: bool = True,
) -> List[Document]:
    tokenizer = get_tokenizer(embedding_model) if (use_tokenizer and strategy != "recursive_char") else None
    cfg_str = f"{strategy}:{chunk_size}:{chunk_overlap}:{max_tokens}:{overlap_tokens}:{contextual_enrichment}"
    config_hash = hashlib.sha256(cfg_str.encode("utf-8")).hexdigest()[:12]

    out_chunks: List[Document] = []
    for doc in documents:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        base_meta = dict(doc.metadata) if hasattr(doc, "metadata") and isinstance(doc.metadata, dict) else {}
        file_id = base_meta.get("file_id", "unknown")
        file_name = base_meta.get("file_name")
        folder_path = base_meta.get("folder") or base_meta.get("folder_path")

        raw_pieces: List[Dict[str, str]] = []
        if strategy in ("recursive_char", "RecursiveCharacterTextSplitter"):
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            )
            for p in splitter.split_text(text):
                if p.strip():
                    raw_pieces.append({"text": p.strip(), "section_title": ""})
        elif strategy == "token_aware":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=max_tokens,
                chunk_overlap=overlap_tokens,
                length_function=lambda t: count_tokens(t, tokenizer),
                separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            )
            for p in splitter.split_text(text):
                if p.strip():
                    raw_pieces.append({"text": p.strip(), "section_title": ""})
        elif strategy == "structure_aware":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=max_tokens,
                chunk_overlap=overlap_tokens,
                length_function=lambda t: count_tokens(t, tokenizer),
                separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            )
            for sec in _split_markdown_sections(text):
                for p in splitter.split_text(sec["text"]):
                    if p.strip():
                        raw_pieces.append({"text": p.strip(), "section_title": sec["section_title"]})
        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")

        for idx, piece in enumerate(raw_pieces):
            orig_text = piece["text"]
            sec_title = piece["section_title"]
            retrieval_text = (
                enrich_retrieval_text(orig_text, file_name=file_name, section_title=sec_title, folder_path=folder_path)
                if contextual_enrichment
                else orig_text
            )
            c_sha = hashlib.sha256(orig_text.encode("utf-8")).hexdigest()
            cid = make_chunk_id(file_id, config_hash, idx, c_sha)
            meta = dict(base_meta)
            meta.update({
                "chunk_id": cid,
                "chunk_index": idx,
                "content_sha256": c_sha,
                "section_title": sec_title,
                "original_text": orig_text,
                "token_count": count_tokens(retrieval_text, tokenizer),
                "chunking_strategy": strategy,
                "chunking_config_hash": config_hash,
                "chunk_size": len(retrieval_text),
            })
            out_chunks.append(Document(page_content=retrieval_text, metadata=meta))

    return out_chunks
