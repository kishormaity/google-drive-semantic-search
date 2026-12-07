# Chunking Strategies Study

We compared fixed-size character splitting against token-aware recursive splitting and parent-child chunking. Parent-child chunking indexes 250-token child chunks for precise matching and returns 900-token parent chunks to the LLM.