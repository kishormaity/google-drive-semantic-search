import json
from unittest.mock import patch
from fastapi.testclient import TestClient
import api

client = TestClient(api.app)


def test_browser_like_four_question_sequence_resolves_topic(monkeypatch):
    monkeypatch.setenv("APP_MODE", "demo")
    monkeypatch.setenv("PRIMARY_LLM_PROVIDER", "groq")

    login_res = client.post("/api/login", json={"email": ""})
    assert login_res.status_code == 200
    demo_email = login_res.json()["email"]
    conv_id = "conv_e2e_trace_1"

    queries = [
        "Explain cross-encoder reranking.",
        "How much CPU latency does it add?",
        "Which model does it use?",
        "Why is it useful?",
    ]

    with patch("query_engine.stream_llm_groq", side_effect=lambda *a, **kw: iter(["Mocked answer [1]."])):
        traces = []
        for q in queries:
            res = client.post("/api/chat", json={"email": demo_email, "query": q, "conversation_id": conv_id})
            assert res.status_code == 200
            sources, trace = [], {}
            for line in res.text.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if "sources" in d:
                    sources = d["sources"]
                    trace = d.get("trace", {})
            traces.append((q, trace, [s["file_name"] for s in sources]))

    # Q2, Q3, Q4 must all be rewritten with Q1's topic and retrieve reranking_cross_encoder_notes.md
    for q, trace, fnames in traces[1:]:
        assert trace.get("rewritten_query") is not None
        assert "Explain cross-encoder reranking." in (trace.get("rewritten_query") or "")
        assert "reranking_cross_encoder_notes.md" in fnames[:3]
