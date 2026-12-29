"""Ingestion logic, with an in-memory Qdrant and a fake embedder (no GPU needed)."""
import pytest
from qdrant_client import QdrantClient

from app import config
from app.ingest import clean, ingest, load_pages


class FakeEmbedder:
    def embed_query(self, text):
        return [float(len(text)), 1.0, 2.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def run(client, folder):
    return ingest(client, FakeEmbedder(), folder)


def texts(client):
    return [p.payload["text"] for p in client.scroll(config.COLLECTION, limit=1000)[0]]


def test_second_run_adds_nothing(client, tmp_path):
    (tmp_path / "a.txt").write_text("mot " * 1000, encoding="utf-8")
    first, second = run(client, tmp_path), run(client, tmp_path)
    assert first["total"] > 1
    assert second["total"] == first["total"]
    assert second["added"] == second["removed"] == 0


def test_changed_file_replaces_old_chunks(client, tmp_path):
    (tmp_path / "a.txt").write_text("ancien " * 1000, encoding="utf-8")
    run(client, tmp_path)
    (tmp_path / "a.txt").write_text("nouveau", encoding="utf-8")
    run(client, tmp_path)
    assert texts(client) == ["nouveau"]


def test_deleted_file_is_removed(client, tmp_path):
    (tmp_path / "a.txt").write_text("garde", encoding="utf-8")
    (tmp_path / "b.md").write_text("supprime", encoding="utf-8")
    run(client, tmp_path)
    (tmp_path / "b.md").unlink()
    run(client, tmp_path)
    assert texts(client) == ["garde"]


def test_unreadable_file_keeps_old_chunks_and_others_continue(client, tmp_path):
    (tmp_path / "a.txt").write_text("contenu", encoding="utf-8")
    run(client, tmp_path)
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "c.txt").write_text("autre", encoding="utf-8")
    report = run(client, tmp_path)
    assert set(report["errors"]) == {"a.txt", "bad.pdf"}
    assert sorted(texts(client)) == ["autre", "contenu"]


def test_empty_folder_does_not_wipe_the_index(client, tmp_path):
    (tmp_path / "a.txt").write_text("contenu", encoding="utf-8")
    run(client, tmp_path)
    (tmp_path / "a.txt").unlink()
    with pytest.raises(RuntimeError):
        run(client, tmp_path)
    assert texts(client) == ["contenu"]


def test_text_cleaning_and_old_encoding(tmp_path):
    assert clean("\uf0b4 𝑓 = x²") == "• f = x²"
    (tmp_path / "old.txt").write_bytes("régression".encode("cp1252"))
    assert load_pages(tmp_path / "old.txt") == [(None, "régression")]
