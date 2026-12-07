from typing import Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class CorpusDocument(BaseModel):
    document_id: str
    filename: str
    relative_path: str
    mime_type: str
    folder: str
    created_time: str
    modified_time: str
    content_sha256: str
    document_category: str
    source_type: str = "synthetic_local"
    source_url: Optional[str] = None


class CorpusManifest(BaseModel):
    dataset_version: str
    corpus_hash: str
    documents: List[CorpusDocument]


class EvidenceAnchor(BaseModel):
    document_id: str
    section_id: str
    description: str


class QueryRecord(BaseModel):
    query_id: str
    category: Literal[
        "exact_lookup",
        "keyword",
        "semantic",
        "factual",
        "metadata",
        "multi_doc",
        "ambiguous",
        "unanswerable",
        "conversational",
    ]
    split: Literal["dev", "test"]
    query: str
    answerable: bool
    relevant_document_ids: List[str] = Field(default_factory=list)
    expected_evidence: List[EvidenceAnchor] = Field(default_factory=list)
    expected_facts: List[str] = Field(default_factory=list)
    hard_negative_document_ids: List[str] = Field(default_factory=list)
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    expected_filters: Dict[str, str] = Field(default_factory=dict)
    annotation_status: str = "synthetic_author_draft"
    rationale: str = ""


class RelevanceJudgment(BaseModel):
    query_id: str
    document_id: str
    relevance: int = Field(ge=0, le=3)


class RetrievedChunk(BaseModel):
    query_id: str
    document_id: str
    chunk_id: Optional[Union[int, str]] = None
    rank: int
    content: str
    score: Optional[float] = None
    strategy: str = "four_way_dense"
    metadata: Dict = Field(default_factory=dict)
