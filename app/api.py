"""HTTP API around the agent and the ingestion.

Run from the project root: .venv\\Scripts\\python -m app.api
Then open http://127.0.0.1:8000/docs
"""
import logging
import ntpath
import time
import unicodedata
from contextlib import asynccontextmanager
from threading import Lock

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError
from openai import APIConnectionError, AuthenticationError, OpenAIError, RateLimitError
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config
from app.agent import ask, build_agent
from app.ingest import EXTENSIONS, ingest
from app.retriever import make_embedder, make_llm

log = logging.getLogger("api")


class Services:
    """Everything the endpoints need, created once. Tests replace it with fakes."""

    def __init__(self):
        self.client = QdrantClient(
            url=config.QDRANT_URL, timeout=30, check_compatibility=False  # start even if Qdrant is down
        )
        self.agent = build_agent(self.client, make_embedder(), make_llm())
        # Ingestion embeds many chunks, so it uses the GPU (questions are embedded on the CPU).
        self.ingest_embedder = OllamaEmbeddings(
            model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
        )
        self.busy = Lock()  # small GPU: one chat or ingestion at a time, the others wait

    def check_qdrant(self) -> None:
        self.client.get_collections()

    def check_ollama(self) -> None:
        names = {m["name"].removesuffix(":latest") for m in httpx.get(
            f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5
        ).raise_for_status().json()["models"]}
        needed = {config.EMBED_MODEL}
        if config.CHAT_PROVIDER == "ollama":
            needed.add(config.CHAT_MODEL)
        missing = needed - names
        if missing:
            raise RuntimeError(f"model not installed: {', '.join(sorted(missing))}")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class ToolCall(BaseModel):
    tool: str
    input: str


class Tokens(BaseModel):
    """Chat model tokens for the whole question: every agent decision plus the answer."""
    input: int
    output: int


class ChatResponse(BaseModel):
    answer: str
    found: bool = Field(description="false when the documents do not contain the answer")
    sources: list[str]
    tools: list[ToolCall]
    latency_ms: int = Field(description="includes waiting for another request to finish")
    tokens: Tokens
    model: str
    cost_usd: float | None = Field(description="0 for a local model, null when no price is set")


class IngestResponse(BaseModel):
    files: dict[str, int] = Field(description="chunks per file")
    added: int
    removed: int
    total: int
    errors: dict[str, str]
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    services: dict[str, str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.services = Services()
    yield
    app.state.services.client.close()


app = FastAPI(title="GenAI Assistant", lifespan=lifespan)


def get_services(request: Request) -> Services:
    return request.app.state.services


def cost_usd(tokens: Tokens) -> float | None:
    """Cost of the chat model. Embeddings always run locally, so they cost nothing."""
    if config.CHAT_PROVIDER == "ollama":
        return 0.0
    if config.HOSTED_PRICE_INPUT is None or config.HOSTED_PRICE_OUTPUT is None:
        return None
    return (tokens.input * config.HOSTED_PRICE_INPUT + tokens.output * config.HOSTED_PRICE_OUTPUT) / 1e6


def elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = time.perf_counter()
    status = 500  # kept if the endpoint crashes
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        log.info("%s %s -> %d in %d ms", request.method, request.url.path, status, elapsed_ms(start))


@app.exception_handler(ConnectionError)  # Ollama does not answer
@app.exception_handler(httpx.TransportError)  # Ollama stops during a request
@app.exception_handler(ResponseError)  # Ollama error, such as a missing model
@app.exception_handler(ResponseHandlingException)  # Qdrant does not answer
@app.exception_handler(UnexpectedResponse)  # Qdrant error, such as a missing collection
def service_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("%s: %s", type(exc).__name__, exc)
    if isinstance(exc, UnexpectedResponse) and exc.status_code == 404:
        return JSONResponse({"detail": "No documents indexed yet. Call POST /ingest first."}, 409)
    name = "Qdrant" if isinstance(exc, (ResponseHandlingException, UnexpectedResponse)) else "Ollama"
    return JSONResponse({"detail": f"{name} is not available. See GET /health."}, 503)


@app.exception_handler(OpenAIError)  # the hosted model refuses or does not answer
def hosted_error(request: Request, exc: OpenAIError) -> JSONResponse:
    # Only the type and status: the provider's message can contain part of the key.
    log.error("hosted model: %s (status %s)", type(exc).__name__, getattr(exc, "status_code", None))
    reason = {
        AuthenticationError: "it refused the API key. Check HOSTED_API_KEY.",
        RateLimitError: "rate limit or credit reached.",
    }.get(type(exc), "it is not reachable." if isinstance(exc, APIConnectionError)
          else "it refused the request. Check HOSTED_MODEL and HOSTED_BASE_URL.")
    return JSONResponse({"detail": f"Hosted model error: {reason}"}, 503)


# The endpoints are plain "def": FastAPI runs them in threads, so /health still answers
# while a slow question is running.
@app.get("/health", responses={503: {"model": HealthResponse}})
def health(services: Services = Depends(get_services)) -> HealthResponse:
    found = {}
    for name, check in (("qdrant", services.check_qdrant), ("ollama", services.check_ollama)):
        try:
            check()
            found[name] = "ok"
        except Exception as exc:
            log.warning("%s check failed: %s", name, exc)
            found[name] = str(exc) if isinstance(exc, RuntimeError) else "not reachable"
    healthy = all(state == "ok" for state in found.values())
    result = HealthResponse(status="ok" if healthy else "degraded", services=found)
    return result if healthy else JSONResponse(result.model_dump(), 503)


def update_index(services: Services) -> dict:
    """Run the ingestion. The caller must hold services.busy."""
    try:
        report = ingest(services.client, services.ingest_embedder, config.DOCS_DIR)
    except RuntimeError as exc:  # empty folder, or collection made with another model
        raise HTTPException(409, str(exc)) from exc
    log.info("ingest: added %d, removed %d, total %d, %d error(s)",
             report["added"], report["removed"], report["total"], len(report["errors"]))
    return report


@app.post("/ingest")
def run_ingest(services: Services = Depends(get_services)) -> IngestResponse:
    """Make the index match the documents folder."""
    start = time.perf_counter()
    with services.busy:
        report = update_index(services)
    return IngestResponse(**report, latency_ms=elapsed_ms(start))


def safe_name(filename: str | None) -> str:
    """Keep only the file name (never a folder) and refuse names that Windows cannot store."""
    name = unicodedata.normalize("NFC", ntpath.basename(filename or ""))
    if not name or name.startswith(".") or len(name) > 150 or ntpath.isreserved(name):
        raise HTTPException(422, "Invalid file name.")
    if ntpath.splitext(name)[1].lower() not in EXTENSIONS:
        raise HTTPException(415, f"Only these files are accepted: {', '.join(sorted(EXTENSIONS))}")
    return name


@app.post("/upload")
def upload(file: UploadFile, services: Services = Depends(get_services)) -> IngestResponse:
    """Save one new document and index it. An existing file is never replaced."""
    start = time.perf_counter()
    name = safe_name(file.filename)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    path = config.DOCS_DIR / name
    with services.busy:
        config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as out:  # x: fails if the file exists
                out.write(data)
        except FileExistsError as exc:
            raise HTTPException(409, f"A file named {name} already exists.") from exc
        try:
            report = update_index(services)
            if name in report["errors"]:
                raise HTTPException(422, f"Cannot read {name}: {report['errors'][name]}")
        except Exception:
            path.unlink()  # only the file we just created, so the user can try again
            raise
    return IngestResponse(**report, latency_ms=elapsed_ms(start))


@app.post("/chat")
def chat(body: ChatRequest, services: Services = Depends(get_services)) -> ChatResponse:
    """Answer one question. There is no memory: each question is independent."""
    start = time.perf_counter()
    usage = UsageMetadataCallbackHandler()
    with services.busy:
        result = ask(services.agent, body.question, callbacks=[usage])
    counts = usage.usage_metadata.values()  # one entry per model
    tokens = Tokens(
        input=sum(c["input_tokens"] for c in counts),
        output=sum(c["output_tokens"] for c in counts),
    )
    response = ChatResponse(
        answer=result.text,
        found=result.found,
        sources=result.sources,
        tools=[ToolCall(tool=tool, input=arg) for tool, arg in result.tools],
        latency_ms=elapsed_ms(start),
        tokens=tokens,
        model=config.CHAT_MODEL if config.CHAT_PROVIDER == "ollama" else config.HOSTED_MODEL,
        cost_usd=cost_usd(tokens),
    )
    log.info("chat: found=%s tools=%s sources=%d tokens=%d+%d cost_usd=%s", response.found,
             [t.tool for t in response.tools], len(response.sources),
             tokens.input, tokens.output, response.cost_usd)
    return response


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s | %(message)s")
    log.setLevel(logging.INFO)
    logging.getLogger("agent").setLevel(logging.INFO)
    # Local only by default: there is no login. Our middleware already logs each request.
    uvicorn.run(app, host=config.API_HOST, port=8000, access_log=False)


if __name__ == "__main__":
    main()
