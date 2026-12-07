from langchain_core.documents import Document
from chunking import chunk_documents


def test_structure_aware_and_contextual_enrichment():
    doc = Document(
        page_content="# Intro\n\nThis is the introduction.\n\n## Methods\n\nWe use BM25 and FAISS.",
        metadata={"file_id": "d1", "file_name": "report.md", "folder": "rag"},
    )
    chunks = chunk_documents(
        [doc],
        strategy="structure_aware",
        max_tokens=192,
        overlap_tokens=48,
        contextual_enrichment=True,
        use_tokenizer=False,
    )
    assert len(chunks) >= 2
    assert chunks[0].metadata["section_title"] == "Intro"
    assert chunks[1].metadata["section_title"] == "Methods"
    assert chunks[1].page_content.startswith("[Document: report.md | Folder: rag | Section: Methods]")
    assert chunks[1].metadata["original_text"] == "## Methods\n\nWe use BM25 and FAISS."


def test_deterministic_chunk_ids_and_empty_doc():
    doc = Document(page_content="Hello world", metadata={"file_id": "d1"})
    c1 = chunk_documents([doc], strategy="token_aware", use_tokenizer=False)
    c2 = chunk_documents([doc], strategy="token_aware", use_tokenizer=False)
    assert c1[0].metadata["chunk_id"] == c2[0].metadata["chunk_id"]
    assert chunk_documents([Document(page_content="   ", metadata={"file_id": "d2"})], use_tokenizer=False) == []
