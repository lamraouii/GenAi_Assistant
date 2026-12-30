"""Settings, read from .env (defaults match .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5-coder:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
NUM_CTX = int(os.getenv("NUM_CTX", "4096"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION", "genai_assistant_docs")
DOCS_DIR = ROOT / os.getenv("DOCS_DIR", "data/docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
EMBED_QUERY_ON_CPU = os.getenv("EMBED_QUERY_ON_CPU", "true").lower() == "true"
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "4"))
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
