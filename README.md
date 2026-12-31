# GenAI Assistant

A chat assistant that answers questions from your own documents (PDF, TXT, MD), in French or English. It shows the file and page behind each answer, and says "I don't know" when the documents don't contain it. Everything can run locally, with no API key.

![The chat page](docs/screenshot.png)

## What it does

- **Answers with sources.** The model cites excerpt numbers and the code turns them into file and page, so it cannot invent a source. An answer without a valid citation is refused.
- **Agent with three tools:** document search, a safe calculator (no `eval`) and a list of the documents. The number of tool calls is limited.
- **Clean indexing.** Indexing twice adds no duplicates, and changed or deleted files are updated.
- **REST API** with latency, token counts and cost for each question.
- **Local or hosted chat model,** chosen in `.env`.

## How it works

```mermaid
flowchart LR
    U[User] --> UI[Streamlit page]
    UI --> API[FastAPI]
    API --> D{Agent decides}
    D -->|search| S[Document search]
    D -->|compute| C[Calculator]
    D -->|list| L[List of documents]
    S & C & L --> D
    D -->|enough results| A[Answer with sources, or I don't know]
    S <--> Q[(Qdrant)]
    F[PDF, TXT, MD] --> I[Split and embed] --> Q
```

| Part | Technology |
|---|---|
| Agent | LangGraph, LangChain |
| Chat model | `qwen2.5-coder:7b` with Ollama, or an OpenAI-compatible API |
| Embeddings | `bge-m3` with Ollama |
| Vector database | Qdrant |
| API and interface | FastAPI, Streamlit |
| Evaluation | RAGAS |

## Run it

You need [Docker](https://www.docker.com/) and [Ollama](https://ollama.com/). It was built and tested on Windows with 16 GB of RAM and an RTX 2060 (6 GB).

**1. Get the models and start Qdrant**

```
ollama pull qwen2.5-coder:7b
ollama pull bge-m3
docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant:v1.18.3
```

If you already have a Qdrant on port 6333, use that one: the app creates its own collection.

**2. Start the app** from the project folder

```
docker compose up -d --build
```

**3. Open http://127.0.0.1:8501,** upload a document in the sidebar and ask about it. The API documentation is at http://127.0.0.1:8000/docs.

To index many files at once, put them in `data/docs`, then call `POST /ingest` from the API documentation page. To stop the app: `docker compose down`.

### Without Docker for the app

Python 3.13 is required, and Qdrant must still be running. On Windows:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m app.api
```

Then in a second terminal:

```
.venv\Scripts\python -m streamlit run ui/streamlit_app.py
```

### Settings

The defaults work without a `.env` file. To change them, copy `.env.example` to `.env`. For a hosted model, set `CHAT_PROVIDER=hosted` with its address, name, key and prices. Questions and document excerpts are then sent to that provider.

## API

| Endpoint | Role |
|---|---|
| `GET /health` | State of Qdrant and Ollama |
| `POST /ingest` | Make the index match `data/docs` |
| `POST /upload` | Add and index one document |
| `POST /chat` | Answer, sources, tools used, latency, tokens and cost |

## Evaluation

16 questions on three French course PDFs: 13 with an answer in the documents and 3 without. Two chunk sizes were compared, on the local model.

| | 1000 characters | 400 characters |
|---|---|---|
| Expected page cited | 13/13 | 13/13 |
| Correct "I don't know" | 3/3 | 3/3 |
| Faithfulness | 0.92 | 0.90 |
| Answer relevancy | 0.61 | 0.58 |
| Context precision | 0.84 | 0.75 |
| Context recall | 1.00 | 0.98 |
| Latency, median / max | 10.3 / 17.5 s | 8.8 / 17.7 s |

I kept 1000 characters: with 400, one slide was cut and its answer was incomplete (3 points out of 6).

These numbers are a guide, not proof:

- It is a single run on a small set, with questions close to the wording of the slides.
- The same 7B model writes the answers and judges them. Some scores are wrong: one correct answer got 0 for relevancy.
- Citing the right page is not the same as being right. Reading the answers showed a wrong formula that these scores do not make obvious.

Details are in [eval/results/summary.md](eval/results/summary.md). The evaluation needs the same three PDFs, which are not in this repository. With your own documents, write your own [questions](eval/questions.jsonl), then run:

```
.venv\Scripts\python -m pip install -r requirements-eval.txt
.venv\Scripts\python -m eval.run_eval
```

## Tests

```
.venv\Scripts\python -m pytest -q
```

They use fake models and an in-memory Qdrant, so they need no GPU.

## Limits

- **Formulas:** PDF text extraction loses fractions and matrices, so formulas can be wrong.
- **Images and scanned PDFs** are not read.
- **Language:** some English questions are answered in French when the document is in French.
- **No memory:** each question is independent.
- **One question at a time,** because the GPU is small. Others wait.
- **No login:** it is meant for one computer and only listens on 127.0.0.1.
- **Hosted mode** has not been tested with a real provider, only with Ollama's OpenAI-compatible address.

## Project structure

```
app/       settings, ingestion, search, agent, calculator, API
ui/        Streamlit page
eval/      questions, evaluation script, results
scripts/   live checks (need Ollama and Qdrant)
tests/     unit tests
```
