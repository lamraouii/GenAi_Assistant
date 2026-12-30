"""HTTP API around the agent and the ingestion.

Run from the project root: .venv\\Scripts\\python -m app.api
Then open http://127.0.0.1:8000/docs
"""
import logging
import time
from contextlib import asynccontextmanager
from threading import Lock

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config
from app.agent import ask, build_agent
from app.ingest import ingest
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
        missing = {config.CHAT_MODEL, config.EMBED_MODEL} - names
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


@app.post("/ingest")
def run_ingest(services: Services = Depends(get_services)) -> IngestResponse:
    """Make the index match the documents folder."""
    start = time.perf_counter()
    with services.busy:
        try:
            report = ingest(services.client, services.ingest_embedder, config.DOCS_DIR)
        except RuntimeError as exc:  # empty folder, or collection made with another model
            raise HTTPException(409, str(exc)) from exc
    log.info("ingest: added %d, removed %d, total %d, %d error(s)",
             report["added"], report["removed"], report["total"], len(report["errors"]))
    return IngestResponse(**report, latency_ms=elapsed_ms(start))


@app.post("/chat")
def chat(body: ChatRequest, services: Services = Depends(get_services)) -> ChatResponse:
    """Answer one question. There is no memory: each question is independent."""
    start = time.perf_counter()
    usage = UsageMetadataCallbackHandler()
    with services.busy:
        result = ask(services.agent, body.question, callbacks=[usage])
    counts = usage.usage_metadata.values()  # one entry per model
    response = ChatResponse(
        answer=result.text,
        found=result.found,
        sources=result.sources,
        tools=[ToolCall(tool=tool, input=arg) for tool, arg in result.tools],
        latency_ms=elapsed_ms(start),
        tokens=Tokens(
            input=sum(c["input_tokens"] for c in counts),
            output=sum(c["output_tokens"] for c in counts),
        ),
    )
    log.info("chat: found=%s tools=%s sources=%d tokens=%d+%d", response.found,
             [t.tool for t in response.tools], len(response.sources),
             response.tokens.input, response.tokens.output)
    return response


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s | %(message)s")
    log.setLevel(logging.INFO)
    logging.getLogger("agent").setLevel(logging.INFO)
    # Local only: there is no login. Our middleware already logs each request.
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
