# Cross-Encoder Reranking Notes

Unlike bi-encoders that encode query and document independently, cross-encoders process [CLS] query [SEP] document [SEP] jointly with full self-attention. Reranking top-20 candidates to top-5 with ms-marco-MiniLM-L-6-v2 adds ~80ms on CPU.