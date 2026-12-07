from unittest.mock import MagicMock, patch
from langchain_community.vectorstores import FAISS
import pytest
import query_engine


def test_query_llm_primary_success(synthetic_chunks, fake_embeddings):
    vs = FAISS.from_documents(synthetic_chunks, fake_embeddings)
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="Alice is a Senior ML Engineer.")

    with patch("query_engine.ChatGoogleGenerativeAI", return_value=mock_llm):
        res = query_engine.query_llm(vs, "Who is Alice?", evaluate_response=False)

    assert "Alice is a Senior ML Engineer." in res
    assert "Sources Used:" in res
    assert "https://drive.google.com/file/d/file_1/view" in res


def test_query_llm_fallback_to_groq(synthetic_chunks, fake_embeddings, monkeypatch):
    vs = FAISS.from_documents(synthetic_chunks, fake_embeddings)
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")

    with patch("query_engine.ChatGoogleGenerativeAI", side_effect=RuntimeError("Gemini down")), \
         patch("query_engine.query_llm_groq", return_value="Fallback answer from Groq."):
        res = query_engine.query_llm(vs, "Who is Alice?", evaluate_response=False)

    assert "Fallback answer from Groq." in res


def test_query_llm_both_providers_fail(synthetic_chunks, fake_embeddings, monkeypatch):
    vs = FAISS.from_documents(synthetic_chunks, fake_embeddings)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with patch("query_engine.ChatGoogleGenerativeAI", side_effect=RuntimeError("Gemini down")):
        with pytest.raises(RuntimeError, match="Gemini down"):
            query_engine.query_llm(vs, "Who is Alice?", evaluate_response=False)
