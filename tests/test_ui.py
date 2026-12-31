"""Streamlit page with a fake API."""
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "ui" / "streamlit_app.py")
RESULT = {
    "answer": "Il dort [1].", "found": True, "sources": ["[1] chat.txt, page 2"],
    "tools": [{"tool": "search_documents", "input": "chat"}],
    "latency_ms": 1500, "tokens": {"input": 300, "output": 30},
    "model": "qwen", "cost_usd": 0.0,
}


@pytest.fixture
def page(monkeypatch):
    def start(reply):
        calls = []

        def post(url, **kwargs):
            calls.append((url, kwargs))
            if isinstance(reply, Exception):
                raise reply
            return reply
        monkeypatch.setattr(httpx, "post", post)
        return AppTest.from_file(PAGE, default_timeout=20).run(), calls
    return start


def test_chat_shows_answer_sources_latency_and_tokens(page):
    at, calls = page(httpx.Response(200, json=RESULT))
    at.chat_input[0].set_value("Que fait le chat ?").run()
    assert not at.exception
    assert calls[0][0].endswith("/chat") and calls[0][1]["json"] == {"question": "Que fait le chat ?"}
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "Il dort [1]." in [m.value for m in at.markdown]
    assert [t.value for t in at.text] == ["[1] chat.txt, page 2"]
    assert r"1.5 s · 300 tokens in, 30 out · \$0 · tools: search_documents · qwen" in [c.value for c in at.caption]


@pytest.mark.parametrize("cost, text", [(0.00123, r"\$0.00123"), (None, "cost unknown")])
def test_hosted_cost_is_shown(page, cost, text):
    at, _ = page(httpx.Response(200, json=RESULT | {"cost_usd": cost}))
    at.chat_input[0].set_value("Que fait le chat ?").run()
    assert not at.exception and text in at.caption[-1].value


@pytest.mark.parametrize("reply, text", [
    (httpx.ConnectError("no"), "not reachable"),
    (httpx.ReadTimeout("slow"), "too long"),
    (httpx.Response(503, json={"detail": "Ollama is not available."}), "Ollama is not available."),
    (httpx.Response(500, text="Internal Server Error"), "Internal Server Error"),
])
def test_errors_are_shown(page, reply, text):
    at, _ = page(reply)
    at.chat_input[0].set_value("Bonjour").run()
    assert not at.exception and text in at.error[0].value


def test_upload_sends_the_file(page):
    at, calls = page(httpx.Response(200, json={"added": 2, "total": 102}))
    at.file_uploader[0].set_value(("note.md", b"hello", "text/markdown"))
    at.button[0].click().run()
    assert not at.exception
    assert calls[0][0].endswith("/upload") and calls[0][1]["files"] == {"file": ("note.md", b"hello")}
    assert "note.md: 2 chunks added, 102 in total." in at.success[0].value
