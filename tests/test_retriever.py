"""Citation and refusal logic, with a fake chat model (no GPU needed)."""
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from app.ingest import ingest
from app.retriever import DONT_KNOW, answer, search


class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, float("chat" in text), float("chien" in text)]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=self.reply)


@pytest.fixture
def client(tmp_path):
    (tmp_path / "chat.txt").write_text("Le chat dort. " * 5, encoding="utf-8")
    (tmp_path / "chien.txt").write_text("Le chien court. " * 5, encoding="utf-8")
    (tmp_path / "titre.txt").write_text("chat", encoding="utf-8")
    client = QdrantClient(":memory:")
    ingest(client, FakeEmbedder(), tmp_path)
    return client


def ask(client, reply):
    return answer("Que fait le chat ?", client, FakeEmbedder(), FakeLLM(reply))


def test_search_returns_best_first_and_skips_titles(client):
    found = search("chat", client, FakeEmbedder())
    assert [c.source for c in found] == ["chat.txt", "chien.txt"]


def test_citation_becomes_a_source(client):
    result = ask(client, "Il dort [1].")
    assert result.found and result.sources == ["[1] chat.txt"]


def test_grouped_citations(client):
    assert ask(client, "Dort, court [1, 2].").sources == ["[1] chat.txt", "[2] chien.txt"]


@pytest.mark.parametrize("reply", ["NO_ANSWER", "Il dort.", "Il dort [9].", ""])
def test_refuses_without_a_valid_source(client, reply):
    result = ask(client, reply)
    assert not result.found and result.text == DONT_KNOW and result.sources == []
