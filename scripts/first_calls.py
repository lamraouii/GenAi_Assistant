"""Step 1 check: one chat answer, one embedding, one Qdrant connection.

Run from the project root: .venv\\Scripts\\python -m scripts.first_calls
"""
import sys
import time

from langchain_ollama import ChatOllama, OllamaEmbeddings
from qdrant_client import QdrantClient

from app import config


def check_chat() -> str:
    llm = ChatOllama(
        model=config.CHAT_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        num_ctx=config.NUM_CTX,
        temperature=0,
    )
    reply = llm.invoke("In one short sentence, what is a vector database?")
    if not reply.content:
        raise RuntimeError("empty answer")
    meta = reply.response_metadata
    speed = meta["eval_count"] / (meta["eval_duration"] / 1e9)
    return f"{reply.content!r} ({meta['eval_count']} tokens, {speed:.1f} tokens/s)"


def check_embedding() -> str:
    embedder = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    vector = embedder.embed_query("Bonjour, ceci est un test.")
    if not vector:
        raise RuntimeError("empty vector")
    return f"{config.EMBED_MODEL} returned {len(vector)} dimensions"


def check_qdrant() -> str:
    client = QdrantClient(url=config.QDRANT_URL, timeout=10)
    names = sorted(c.name for c in client.get_collections().collections)
    return f"connected, existing collections: {names}"


def main() -> int:
    failed = 0
    for name, check in [("chat", check_chat), ("embedding", check_embedding), ("qdrant", check_qdrant)]:
        start = time.perf_counter()
        try:
            result, status = check(), "OK  "
        except Exception as exc:  # report every check, even after a failure
            result, status = f"{type(exc).__name__}: {exc}", "FAIL"
            failed += 1
        print(f"[{status}] {name} ({time.perf_counter() - start:.1f}s): {result}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
