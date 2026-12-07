import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple
from evaluation.schemas import CorpusManifest, QueryRecord, RelevanceJudgment


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus_manifest(dataset_dir: str) -> CorpusManifest:
    manifest_path = os.path.join(dataset_dir, "corpus_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    manifest = CorpusManifest(**data)

    seen_ids = set()
    for doc in manifest.documents:
        if doc.document_id in seen_ids:
            raise ValueError(f"Duplicate document_id in manifest: {doc.document_id}")
        seen_ids.add(doc.document_id)
        doc_path = os.path.join(dataset_dir, doc.relative_path)
        if not os.path.exists(doc_path):
            raise FileNotFoundError(f"Corpus document missing: {doc_path}")
    return manifest


def load_queries(dataset_dir: str, split: Optional[str] = None, valid_doc_ids: Optional[set] = None) -> List[QueryRecord]:
    queries_path = os.path.join(dataset_dir, "queries.jsonl")
    queries: List[QueryRecord] = []
    seen_qids = set()
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = QueryRecord(**json.loads(line))
            if q.query_id in seen_qids:
                raise ValueError(f"Duplicate query_id: {q.query_id}")
            seen_qids.add(q.query_id)
            if valid_doc_ids is not None:
                for did in q.relevant_document_ids:
                    if did not in valid_doc_ids:
                        raise ValueError(f"Query {q.query_id} references unknown document_id: {did}")
            if split is None or split == "all" or q.split == split:
                queries.append(q)
    return queries


def load_relevance_judgments(dataset_dir: str, valid_doc_ids: Optional[set] = None) -> Dict[str, Dict[str, int]]:
    rj_path = os.path.join(dataset_dir, "relevance_judgments.jsonl")
    judgments: Dict[str, Dict[str, int]] = {}
    with open(rj_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rj = RelevanceJudgment(**json.loads(line))
            if valid_doc_ids is not None and rj.document_id not in valid_doc_ids:
                raise ValueError(f"Judgment for {rj.query_id} references unknown document_id: {rj.document_id}")
            judgments.setdefault(rj.query_id, {})[rj.document_id] = rj.relevance
    return judgments


def load_dataset(dataset_dir: str, split: Optional[str] = None) -> Tuple[CorpusManifest, List[QueryRecord], Dict[str, Dict[str, int]]]:
    manifest = load_corpus_manifest(dataset_dir)
    valid_ids = {d.document_id for d in manifest.documents}
    queries = load_queries(dataset_dir, split=split, valid_doc_ids=valid_ids)
    judgments = load_relevance_judgments(dataset_dir, valid_doc_ids=valid_ids)
    return manifest, queries, judgments
