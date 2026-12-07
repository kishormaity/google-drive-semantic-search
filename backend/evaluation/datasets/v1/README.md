# Evaluation Dataset v1

- **Corpus**: 20 synthetic documents (`documents/`), `corpus_manifest.json`
- **Queries**: 42 queries (`queries.jsonl`) across 9 categories (`dev`: 26, `test`: 16; `answerable`: 38, `unanswerable`: 4)
- **Relevance Judgments**: Graded 0–3 (`relevance_judgments.jsonl`), `annotation_status: synthetic_author_draft`

## Human Review Checklist
- [ ] Verify synthetic documents contain no personal/private data.
- [ ] Review `relevant_document_ids` and graded `relevance` (0–3) for each query.
- [ ] Confirm `unanswerable` queries (Q035–Q038) have no supporting evidence in `documents/`.
- [ ] Update `annotation_status` to `human_verified` after review.
