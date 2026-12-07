from typing import Dict, List, Tuple
from langchain_core.documents import Document


def reciprocal_rank_fusion(
    rankings: List[List[Document]],
    k: int = 60,
    top_n: int = 20,
) -> List[Tuple[Document, float]]:
    """
    Standard Reciprocal Rank Fusion: RRF(d) = sum(1 / (k + rank)).
    Uses 1-based ranks and stable chunk_id as fusion identity.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for ranking in rankings:
        seen_in_ranking = set()
        for rank, doc in enumerate(ranking, start=1):
            cid = str(doc.metadata.get("chunk_id") or f"{doc.metadata.get('file_id', 'unk')}:{hash(doc.page_content)}")
            if cid in seen_in_ranking:
                continue
            seen_in_ranking.add(cid)
            doc_map[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))

    fused = [(doc_map[cid], score) for cid, score in scores.items()]
    fused.sort(key=lambda x: (-x[1], str(x[0].metadata.get("chunk_id", ""))))
    return fused[:top_n]
