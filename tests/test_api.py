"""API endpoints with fake services (no GPU, no Qdrant server needed)."""
import logging
from threading import Lock
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config
from app.agent import build_agent
from app.api import app, get_services


class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def message(text):
    return AIMessage(
        text, response_metadata={"model_name": "fake"},
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


class FakeChat(GenericFakeChatModel):
    """A real LangChain model class, so the token callback is really exercised."""

    def with_structured_output(self, schema, method):
        return self | RunnableLambda(lambda m: schema.model_validate_json(m.content))


def fake_services(replies=()):
    client, embedder = QdrantClient(":memory:"), FakeEmbedder()
    llm = FakeChat(messages=iter([message(r) for r in replies]))
    return SimpleNamespace(
        client=client, agent=build_agent(client, embedder, llm), ingest_embedder=embedder,
        busy=Lock(), check_qdrant=lambda: None, check_ollama=lambda: None,
    )


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path)
    (tmp_path / "chat.txt").write_text("Le chat dort. " * 5, encoding="utf-8")

    def start(services):
        app.dependency_overrides[get_services] = lambda: services
        return TestClient(app)  # without "with": the real services are never created
    yield start
    app.dependency_overrides.clear()


def test_health(api):
    services = fake_services()
    assert api(services).get("/health").json() == {
        "status": "ok", "services": {"qdrant": "ok", "ollama": "ok"}}

    def down():
        raise httpx.ConnectError("refused")
    services.check_ollama = down
    response = api(services).get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded", "services": {"qdrant": "ok", "ollama": "not reachable"}}


def test_ingest_twice_adds_nothing(api):
    client = api(fake_services())
    first, second = client.post("/ingest").json(), client.post("/ingest").json()
    assert (first["added"], first["total"], first["files"]) == (1, 1, {"chat.txt": 1})
    assert (second["added"], second["total"]) == (0, 1)


def test_ingest_empty_folder(api, tmp_path):
    (tmp_path / "chat.txt").unlink()
    response = api(fake_services()).post("/ingest")
    assert response.status_code == 409 and "No PDF" in response.json()["detail"]


def test_chat_counts_tokens_of_decisions_and_answer(api, caplog):
    caplog.set_level(logging.INFO, logger="api")
    client = api(fake_services([
        '{"action": "search_documents", "input": "chat"}',
        '{"missing": "nothing", "action": "finish", "input": ""}',
        "Il dort [1].",
    ]))
    client.post("/ingest")
    body = client.post("/chat", json={"question": "Que fait le chat ?"}).json()
    assert body.pop("latency_ms") >= 0
    assert body == {
        "answer": "Il dort [1].", "found": True, "sources": ["[1] chat.txt"],
        "tools": [{"tool": "search_documents", "input": "chat"}],
        "tokens": {"input": 300, "output": 30},
    }
    assert "POST /chat -> 200" in caplog.text and "tokens=300+30" in caplog.text


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "  \n"}, {"question": "x" * 1001}])
def test_chat_rejects_bad_questions(api, body):
    assert api(fake_services()).post("/chat", json=body).status_code == 422


@pytest.mark.parametrize("error, status, text", [
    (ConnectionError("no"), 503, "Ollama"),
    (ResponseHandlingException(OSError("no")), 503, "Qdrant"),
    (UnexpectedResponse(404, "Not Found", b"", httpx.Headers()), 409, "/ingest"),
])
def test_chat_service_errors(api, error, status, text):
    services = fake_services()

    def fail(*args):
        raise error
    services.agent = SimpleNamespace(invoke=fail)
    client = api(services)
    response = client.post("/chat", json={"question": "Bonjour"})
    assert response.status_code == status and text in response.json()["detail"]
    assert not services.busy.locked()  # the next request is not blocked


def test_docs_page(api):
    client = api(fake_services())
    assert client.get("/docs").status_code == 200
    assert {"/health", "/ingest", "/chat"} <= client.get("/openapi.json").json()["paths"].keys()
