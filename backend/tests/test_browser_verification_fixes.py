from unittest.mock import MagicMock, patch
from context_builder import validate_citations
from query_engine import stream_llm_groq


def test_stream_llm_groq_enforces_utf8_no_mojibake(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    utf8_payload = 'data: {"choices":[{"delta":{"content":"cross\u2011encoder 80\u202fms \u2014 \u09ac\u09be\u0982\u09b2\u09be \u30101\u3011"}}]}\n\ndata: [DONE]\n\n'.encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.encoding = "ISO-8859-1"  # Simulate requests default when charset is omitted

    def fake_iter_lines(decode_unicode=True):
        enc = mock_resp.encoding or "ISO-8859-1"
        for line in utf8_payload.splitlines():
            yield line.decode(enc) if decode_unicode else line

    mock_resp.iter_lines.side_effect = fake_iter_lines
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("query_engine.requests.post", return_value=mock_resp):
        tokens = list(stream_llm_groq("test"))

    joined = "".join(tokens)
    assert "cross\u2011encoder" in joined
    assert "80\u202fms" in joined
    assert "\u09ac\u09be\u0982\u09b2\u09be" in joined
    assert "â" not in joined


def test_validate_citations_normalizes_unicode_brackets():
    registry = [{"citation_id": 1, "file_name": "a.md"}]
    res = validate_citations("See 【1】 for details.", registry)
    assert res["cited_ids"] == [1]
    assert res["citation_validity"] == 1.0
