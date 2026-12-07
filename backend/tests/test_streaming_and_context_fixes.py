import time
from unittest.mock import patch
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from query_engine import query_llm_native_stream
from query_transformer import rewrite_conversational_query


def test_incremental_streaming_emits_before_completion(fake_embeddings, monkeypatch):
    monkeypatch.setenv("PRIMARY_LLM_PROVIDER", "groq")
    vs = FAISS.from_documents([Document(page_content="Cross-encoder reranking.", metadata={"file_id": "d1", "chunk_id": "c1"})], fake_embeddings)

    def delayed_groq(prompt, model=None, temperature=0.1, timeout_s=20.0):
        for tok in ["First ", "second ", "third."]:
            time.sleep(0.05)
            yield tok

    t0 = time.perf_counter()
    first_token_t = None
    tokens = []
    with patch("retrieval_pipeline.run_retrieval_pipeline", return_value=([Document(page_content="Cross-encoder reranking.", metadata={"file_id": "d1", "chunk_id": "c1"})], {})), \
         patch("query_engine.stream_llm_groq", side_effect=delayed_groq):
        for ev in query_llm_native_stream(vs, "Explain", retrieval_mode="dense"):
            if ev["event"] == "token":
                if first_token_t is None:
                    first_token_t = time.perf_counter() - t0
                tokens.append(ev["text"])
    total_t = time.perf_counter() - t0

    assert tokens == ["First ", "second ", "third."]
    assert first_token_t is not None and first_token_t < total_t


def test_conversational_rewriting_preserves_topic_across_followups():
    history = [
        {"role": "user", "content": "Explain cross-encoder reranking."},
        {"role": "assistant", "content": "It jointly processes query and passage."},
        {"role": "user", "content": "How much CPU latency does it add?"},
        {"role": "assistant", "content": "It adds ~80ms on CPU."},
    ]
    r3 = rewrite_conversational_query("Which model does it use?", history)
    assert r3["rewritten"] is True
    assert "Explain cross-encoder reranking." in r3["standalone_query"]

    # Topic change: new standalone user query overrides older topic
    history_new = history + [{"role": "user", "content": "Tell me about FAISS vector database."}]
    r_new = rewrite_conversational_query("What is its main disadvantage?", history_new)
    assert "FAISS" in r_new["standalone_query"]
