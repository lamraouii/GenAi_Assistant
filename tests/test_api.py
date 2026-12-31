"""API endpoints with fake services (no GPU, no Qdrant server needed)."""
import logging
from threading import Lock
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config
from app.agent import build_agent
from app.api import Tokens, app, cost_usd, get_services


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
    monkeypatch.setattr(config, "CHAT_PROVIDER", "ollama")  # whatever .env says
    monkeypatch.setattr(config, "CHAT_MODEL", "qwen")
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
        "tokens": {"input": 300, "output": 30}, "model": "qwen", "cost_usd": 0.0,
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


def send(client, name, data=b"Bonjour tout le monde. " * 5):
    return client.post("/upload", files={"file": (name, data)})


def test_upload_saves_and_indexes(api, tmp_path):
    response = send(api(fake_services()), "note été.md")
    assert response.status_code == 200
    assert response.json()["files"] == {"chat.txt": 1, "note été.md": 1}
    assert (tmp_path / "note été.md").exists()


def test_upload_never_replaces_a_file(api, tmp_path):
    before = (tmp_path / "chat.txt").read_bytes()
    assert send(api(fake_services()), "chat.txt", b"other").status_code == 409
    assert (tmp_path / "chat.txt").read_bytes() == before


@pytest.mark.parametrize("name", ["../evil.txt", "..\\evil.txt", "C:\\x\\evil.txt"])
def test_upload_stays_in_the_folder(api, tmp_path, name):
    assert send(api(fake_services()), name).status_code == 200
    assert {p.name for p in tmp_path.iterdir()} == {"chat.txt", "evil.txt"}
    assert not (tmp_path.parent / "evil.txt").exists()


@pytest.mark.parametrize("name, data, status", [
    ("virus.exe", b"x", 415), ("CON.txt", b"x", 422), ("note:b.txt", b"x", 422), (".txt", b"x", 422),
    ("empty.txt", b"", 422), ("broken.pdf", b"not a pdf", 422), ("big.txt", b"x" * (1024 * 1024 + 1), 413),
])
def test_upload_refused_leaves_nothing(api, tmp_path, monkeypatch, name, data, status):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    assert send(api(fake_services()), name, data).status_code == status
    assert [p.name for p in tmp_path.iterdir()] == ["chat.txt"]


def test_upload_is_undone_when_ollama_is_down(api, tmp_path):
    services = fake_services()

    def fail(text):
        raise ConnectionError("no")
    services.ingest_embedder = SimpleNamespace(embed_query=fail)
    assert send(api(services), "new.txt").status_code == 503
    assert not (tmp_path / "new.txt").exists()


def test_hosted_cost(monkeypatch):
    monkeypatch.setattr(config, "CHAT_PROVIDER", "hosted")
    monkeypatch.setattr(config, "HOSTED_PRICE_INPUT", 2.0)
    monkeypatch.setattr(config, "HOSTED_PRICE_OUTPUT", 10.0)
    assert cost_usd(Tokens(input=1000, output=100)) == pytest.approx(0.003)
    monkeypatch.setattr(config, "HOSTED_PRICE_OUTPUT", None)
    assert cost_usd(Tokens(input=1000, output=100)) is None  # unknown, not free


REQUEST = httpx.Request("POST", "https://example.test")


@pytest.mark.parametrize("error, text", [
    (openai.AuthenticationError("key sk-secret", response=httpx.Response(401, request=REQUEST), body=None), "API key"),
    (openai.RateLimitError("slow", response=httpx.Response(429, request=REQUEST), body=None), "rate limit"),
    (openai.NotFoundError("no model", response=httpx.Response(404, request=REQUEST), body=None), "HOSTED_MODEL"),
    (openai.APITimeoutError(REQUEST), "not reachable"),
])
def test_hosted_errors_are_clear_and_hide_the_key(api, caplog, error, text):
    services = fake_services()

    def fail(*args):
        raise error
    services.agent = SimpleNamespace(invoke=fail)
    response = api(services).post("/chat", json={"question": "Bonjour"})
    assert response.status_code == 503 and text in response.json()["detail"]
    assert "sk-secret" not in response.text + caplog.text
