"""Load documents, split them into chunks, embed them and store them in Qdrant.

Run from the project root: .venv\\Scripts\\python -m app.ingest

Each chunk's ID is computed from its content and position, so a second run finds
the same IDs and adds nothing. Chunks that no longer exist are removed.
"""
import re
import sys
import time
import unicodedata
import uuid
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from app import config

EXTENSIONS = {".pdf", ".txt", ".md"}
BATCH = 32


def clean(text: str) -> str:
    """Make extracted text searchable: plain letters for math italics, normal bullets."""
    text = re.sub(
        "[\U0001d400-\U0001d7ff]", lambda m: unicodedata.normalize("NFKC", m.group()), text
    )
    text = re.sub("[\ue000-\uf8ff]", "•", text)  # private-use symbols from slide fonts
    text = text.replace("\x00", "")
    return unicodedata.normalize("NFC", text).strip()


def load_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return (page number, text) pairs. Text files have no page number."""
    if path.suffix.lower() == ".pdf":
        return [(n, clean(p.extract_text() or "")) for n, p in enumerate(PdfReader(path).pages, 1)]
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # older Windows files
    return [(None, clean(text))]


def make_chunks(path: Path, source: str) -> dict[str, dict]:
    """Split a file page by page, so a chunk never spans two pages. Returns {id: payload}."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = {}
    for page, text in load_pages(path):
        for index, piece in enumerate(splitter.split_text(text)):
            key = "\x1f".join([config.EMBED_MODEL, source, str(page), str(index), piece])
            chunks[str(uuid.uuid5(uuid.NAMESPACE_URL, key))] = {
                "source": source, "page": page, "chunk": index, "text": piece,
            }
    return chunks


def ensure_collection(client: QdrantClient, size: int) -> None:
    if not client.collection_exists(config.COLLECTION):
        client.create_collection(
            config.COLLECTION,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
    found = client.get_collection(config.COLLECTION).config.params.vectors.size
    if found != size:
        raise RuntimeError(
            f"Collection {config.COLLECTION} has {found} dimensions but {config.EMBED_MODEL} "
            f"gives {size}. Set another COLLECTION in .env."
        )


def stored_ids(client: QdrantClient) -> dict[str, set[str]]:
    """Return {source: chunk ids} for everything in the collection."""
    found: dict[str, set[str]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            config.COLLECTION, limit=1000, offset=offset, with_payload=["source"]
        )
        for point in points:
            found.setdefault(point.payload["source"], set()).add(str(point.id))
        if offset is None:
            return found


def ingest(client: QdrantClient, embedder, docs_dir: Path) -> dict:
    """Make the collection match the folder. Returns counts and per-file errors."""
    files = sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:  # protects the index from a wrong or empty folder
        raise RuntimeError(f"No PDF, TXT or MD files in {docs_dir}")

    ensure_collection(client, len(embedder.embed_query("test")))
    stored = stored_ids(client)
    report = {"files": {}, "added": 0, "removed": 0, "errors": {}}
    stale: set[str] = set()

    for path in files:
        source = unicodedata.normalize("NFC", path.relative_to(docs_dir).as_posix())
        old = stored.pop(source, set())
        try:
            chunks = make_chunks(path, source)
            if not chunks:
                raise ValueError("no text found (scanned PDF or empty file?)")
        except Exception as exc:  # one bad file must not stop the others; keep its old chunks
            report["errors"][source] = f"{type(exc).__name__}: {exc}"
            continue
        new = [i for i in chunks if i not in old]
        for start in range(0, len(new), BATCH):
            ids = new[start:start + BATCH]
            payloads = [chunks[i] for i in ids]
            vectors = embedder.embed_documents([p["text"] for p in payloads])
            client.upsert(
                config.COLLECTION, models.Batch(ids=ids, vectors=vectors, payloads=payloads), wait=True
            )
        report["files"][source] = len(chunks)
        report["added"] += len(new)
        stale |= old - chunks.keys()

    for ids in stored.values():  # files that are no longer in the folder
        stale |= ids
    if stale:
        client.delete(config.COLLECTION, models.PointIdsList(points=sorted(stale)), wait=True)
    report["removed"] = len(stale)
    report["total"] = client.count(config.COLLECTION, exact=True).count
    return report


def main() -> int:
    start = time.perf_counter()
    client = QdrantClient(url=config.QDRANT_URL, timeout=30)
    embedder = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    report = ingest(client, embedder, config.DOCS_DIR)
    for source, count in report["files"].items():
        print(f"{count:4d} chunks  {source}")
    for source, error in report["errors"].items():
        print(f"FAILED  {source}: {error}")
    print(
        f"added {report['added']}, removed {report['removed']}, total {report['total']} "
        f"in '{config.COLLECTION}' ({time.perf_counter() - start:.1f}s)"
    )
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
