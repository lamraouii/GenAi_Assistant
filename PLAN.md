# PLAN.md: AI assistant with RAG and an agent

## How to work (Claude Code: follow this every time)
1. Read this whole file first, especially **Fin wslna** and **Notes**.
2. Do **one step only**, the first unchecked one. Then stop and wait.
3. Test the step for real. Tick it only if the check passes. Never invent results or numbers.
4. Before your final answer, update **Fin wslna** and add useful comments under **Notes** (decisions, errors, fixes). A fresh session must be able to continue from this file alone.
5. Commit locally after each step. Never push.
6. End with: what was done, how I can test it, and 3 lines explaining the idea in simple words (I need to explain it in interviews).
7. Keep answers short. Don't reread files you don't need.
8. Ask before installing system software, deleting anything, or touching existing Docker containers, volumes or Qdrant collections.

## Fin wslna (where we are)
- Last finished step: 9 (Docker)
- What works now: `app/config.py` (settings from `.env`) `scripts/first_calls.py` (step 1 checks), `app/ingest.py` (3 course PDFs, 100 chunks in Qdrant collection `genai_assistant_docs`), `app/retriever.py` (search, and answers with file and page or "I don't know"), `app/agent.py` (agent that picks between search, calculator and list of documents), `app/api.py` (FastAPI: `/health`, `/ingest`, `/upload`, `/chat`), `ui/streamlit_app.py` (chat page and file upload), `CHAT_PROVIDER` in `.env` (local or hosted chat model, cost per request; hosted never tested with a real provider), `eval/run_eval.py` (16 questions, results in `eval/results/`), `docker compose up -d` (API and page in containers)
- Next step: 10
- Blocked by: nothing. No new model was needed for the agent

## My machine
- Windows, PowerShell, 16 GB RAM, RTX 2060
- **C: is full.** Project, virtual environment, caches, models and Docker data must be on D:
- Already installed: Python, Ollama with a Qwen model, Qdrant running in Docker

## Goal
A chat assistant that answers from my documents (PDF, TXT, MD, in French or English), shows its sources, and uses an agent to decide when to search or use a tool.

## Stack and choices
- Python, LangChain, LangGraph, Qdrant, Ollama, FastAPI, Streamlit, Docker, RAGAS
- Chat model: the installed Qwen if it supports tool calling and runs well here. Otherwise propose a smaller one and ask.
- Embeddings: `bge-m3` in Ollama
- Model provider is chosen in `.env`. Build Ollama first; the API option comes in step 7.
- Settings in `.env`; commit only `.env.example`
- Check current library documentation before using an API, and pin versions in `requirements.txt`

## Structure
```
app/   config.py, ingest.py, retriever.py, agent.py, api.py
ui/    streamlit_app.py
eval/  questions.jsonl, run_eval.py
data/docs/   (not committed)
tests/
```

## Steps
- [x] **0. Setup.** Check Python version, `ollama list`, GPU memory, the Qdrant port, free space, and that Ollama models and Docker data are on D:. Create `.venv` in the project, `.gitignore` (`.env`, `.venv`, `data/`), and `CLAUDE.md` containing the line `@PLAN.md` plus "Follow the rules in PLAN.md". Create `.claude/settings.json` denying `Read(./.env)` and `Bash(git push *)`.
  Check: versions and findings written under Notes.
- [x] **1. First calls.** Small script: one chat answer and one embedding from Ollama, one connection to Qdrant.
  Check: all three succeed.
- [x] **2. Ingestion.** Load files from `data/docs`, split into chunks, embed, store in a new Qdrant collection with file name and page. Running it twice must not create duplicates.
  Check: the chunk count is the same after a second run.
- [x] **3. RAG answer.** Retrieve the closest chunks and answer only from them, citing file and page. Say "I don't know" when the documents don't contain the answer.
  Check: 3 questions with answers in the documents, 1 without.
- [x] **4. Agent.** LangGraph agent with tools: document search, calculator (no `eval`), list documents. Limit the number of loops.
  Check: logs show the right tool for each kind of question.
- [x] **5. API.** FastAPI: `/health`, `/ingest`, `/chat` (answer, sources, latency, token counts). Log each request.
  Check: tests pass and `/docs` works.
- [x] **6. Interface.** Streamlit chat that calls the API and shows sources, latency and tokens. File upload.
  Check: upload a file and ask about it.
- [x] **7. API provider option.** Let `.env` switch to a hosted model. I add the key myself. Add cost per request using prices from settings (0 for local).
  Check: local mode still works. Mark hosted mode "untested" if I give no key.
- [x] **8. Evaluation.** About 15 questions with expected answers, drafted from my documents for me to correct. RAGAS: faithfulness, answer relevancy, context precision, context recall. One request at a time, since the GPU is small. Compare two chunk sizes.
  Check: real results saved to a file, including failures and latency.
- [x] **9. Docker.** Dockerfile and compose for API and UI, connecting to Ollama and my existing Qdrant through `host.docker.internal`.
  Check: the app answers a question from the containers.
- [ ] **10. README.** What it does, a diagram, how to run, real evaluation results, limits.

## Notes
(Claude Code adds dated comments here.)

### 2026-12-29, step 0
**Versions:** Python 3.13.2, pip 24.3.1 (venv), Ollama 0.40.26, Docker 29.3.1, Git 2.49.0.

**Findings**
- Disk: C: has about 0.9 GB free, D: about 211 GB.
- GPU: RTX 2060, 6144 MiB total, about 5.2 GB free at check time. NVIDIA driver is 457.20 (old). The Ollama log shows it using the GPU through Vulkan, not CUDA. Speed not measured yet.
- Ollama models: `qwen2.5-coder:7b` (4.7 GB, Ollama lists tool support) and `nomic-embed-text`. `bge-m3` is not installed.
- Ollama models are on D: (`D:\AI\models`, from the server log; the `OLLAMA_MODELS` env variable is not set).
- Leftover on C: an unfinished download in `C:\Users\ismai\.ollama\models\blobs` (`sha256-2bada8a7...-partial*`, 4.4 GB, dated 2026-07-07). Not deleted, ask first.
- Docker data is on D: (`D:\DockerData\DockerDesktopWSL`). Docker was stopped; Docker Desktop was started for this check, no container was started or changed.
- Qdrant was NOT running. Two stopped containers both map ports 6333/6334, so only one can run at a time: `qdrant` (volume `qdrant_storage`) and `code-provisioning-qdrant` (volume `codeprovisioning_qdrant_data`, belongs to another project). Suggested: `qdrant`. Collections not checked.

**Decisions**
- pip cache goes to `.cache/pip` in the project, set in `.venv/pip.ini`. Recreate that file if `.venv` is rebuilt.
- `TEMP` is still on C:. Point `TEMP`/`TMP` to a folder on D: before big pip installs.
- Added `.cache/` and Python cache files to `.gitignore`.
- The deny rule `Bash(git push *)` names only the Bash tool, so the PowerShell tool may not be covered. The "never push" rule still applies.

**To watch:** Qwen's 7B weights nearly fill the GPU, so it and `bge-m3` may not fit together. Check in step 1.

### 2026-12-29, after step 0 (user approved all three)
- Qdrant: this project uses the `qdrant` container (v1.18.3, `http://localhost:6333`). It was attached to no Docker network, so its ports were not reachable. Fixed with `docker network connect bridge qdrant` and a restart. Now answers on 6333.
- It already holds collections `code-review` and `code-review-history`. Never touch them; create our own collection.
- Deleted the unfinished July download on C:. It freed almost nothing (C: still under 1 GB free): the file showed 4.4 GB but was mostly empty space.
- `bge-m3` is installed in `D:\AI\models` and returns 1024-dimension vectors (tested).

**Switching to the codeProvisioning project** (same ports, only one Qdrant at a time; its data is in Docker volumes on D:, not changed; switch not tested)
- To it: `docker stop qdrant`, then in `D:\DevProjects\codeProvisioning`: `docker compose start`
- Back: `docker compose stop` there, then `docker start qdrant`
- Never use `docker compose down -v` there: it deletes that project's data.

### 2026-12-29, step 1
**Run:** `.venv\Scripts\python -m scripts.first_calls` from the project root. Exit code 0 if all pass, 1 otherwise (failure case tested too).

**Results:** chat OK (17.0 s including model load, 18.8 tokens/s on one 21-token answer), `bge-m3` OK (1024 dimensions), Qdrant OK.

**Findings**
- `qwen2.5-coder:7b` does NOT make usable tool calls here: in 3 of 3 prompts `tool_calls` was empty and the call came back as JSON text. It also picked the calculator for "Hello!". Fine for steps 2-3, not for the step 4 agent. Needs a replacement; ask the user before downloading.
- The 7B model does not fully fit on the GPU with a 4096 context (13% CPU / 87% GPU).
- After the embedding call only `bge-m3` was still loaded, so expect a reload delay when switching between chat and embeddings.

**Decisions**
- Packages pinned in `requirements.txt` (direct ones only). `TEMP`/`TMP` were pointed to `.cache/tmp` for the pip install; do the same next time.
- Defaults in `app/config.py` match `.env.example`, so no `.env` is needed yet.

### 2026-12-29, step 2
**Run:** `.venv\Scripts\python -m app.ingest`. Tests: `.venv\Scripts\python -m pytest -q` (in-memory Qdrant, no GPU).

**Results:** 1st run added 100 chunks (45 + 23 + 32) in 29.6 s; 2nd run added 0, total still 100. All 100 chunks were checked against the text of the page they cite. 6 tests pass.

**User decision:** do not download another Qwen unless it is really needed. For step 4, first try the installed `qwen2.5-coder:7b` with its JSON-as-text tool calls parsed by our code or with structured output. Ask for a download only if that fails.

**Decisions**
- Documents are 3 French course slide PDFs. The user had put them in `.venv/data`; moved to `data/docs`.
- Chunks never span two pages, so page citations are exact. 1000 characters, 150 overlap; most slides are one chunk.
- Chunk ID = hash of model, file, page, position and text. Ingestion makes the collection match the folder: chunks of changed or deleted files are removed. An unreadable file keeps its old chunks; an empty folder stops with an error.
- `qdrant-client` is used directly: `langchain-qdrant` 1.2.0 needs a client below 1.16.
- `qdrant-client` pinned to 1.18.0 to match server 1.18.3 (1.21.0 gave an incompatibility warning).

**To watch in step 3**
- Similarity scores (4 test queries): best match was 0.60-0.67 for the 3 course questions, 0.40 for an unrelated one. Too few queries to fix a threshold.
- Title-only slides are stored as very short chunks (6 under 50 characters) and can appear for unrelated questions.
- Formulas in the PDFs are extracted as flat text (matrices and fractions lose their layout). Images are not read.

### 2026-12-29, step 3
**Run:** `.venv\Scripts\python -m app.retriever "question"`. Check: `.venv\Scripts\python -m scripts.check_rag`.

**Results:** 6/6: 3 questions with an answer cited the expected page, 3 without were refused (one off-topic, two close to the course topics). In a repeat run, the model itself replied `NO_ANSWER` for all 3 refusals. 13 unit tests pass. 7.5 to 22.1 s per question. This is a small check, not an evaluation (step 8).

**Decisions**
- The model cites excerpt numbers and the code maps them to file and page, so a source cannot be invented. An answer without a valid citation becomes "I don't know".
- No similarity threshold: the model decides if the excerpts contain the answer. Top 5 chunks, title-only chunks (under 50 characters) skipped.
- Questions are embedded on the CPU (`EMBED_QUERY_ON_CPU`): same vectors (cosine 0.999999), and Qwen stays loaded on the GPU. Loading Qwen takes about 20 s. Ingestion still uses the GPU.

**To watch**
- RAM is tight: 0.4 to 1.6 GB free with both models loaded. If the PC slows down, close the browser or set `EMBED_QUERY_ON_CPU=false`.
- Most of the time goes to the 7B chat model. Prompts were about 860 to 1240 tokens in the 3 refusals measured, well under the 4096 context.
- The code checks that a citation exists, not that the cited page really supports the sentence. Step 8 (faithfulness) measures that.

### 2026-12-29, step 4
**Run:** `.venv\Scripts\python -m app.agent "question"` (logs each decision). Check: `.venv\Scripts\python -m scripts.check_agent` (about 3 minutes; add numbers to run only some questions, e.g. `2 6`).

**Results:** 8/8 live questions used the right tool (search, calculator, list, none for a greeting, search + calculator, refusal). 2.6 to 27 s per question, 54 s for the two-tool one. 52 unit tests pass. The step 3 check still gave 6/6 after its citation code was moved to a function. The prompts and code were adjusted while using these questions, so 8/8 is not an evaluation (step 8).

**How it works:** `decide -> tool -> decide ... -> answer`. Each decision is JSON whose shape Ollama enforces (`with_structured_output`, `json_schema`), so the installed `qwen2.5-coder:7b` works and no download is needed.

**Decisions**
- Tool results are numbered evidence and the answer must cite them. Two exceptions in code: an exact calculator value in the answer counts as cited, and so does a file list when it is the only result.
- Limits: `MAX_TOOL_CALLS` (4), at most 8 excerpts per question (to fit the 4096 context), LangGraph `recursion_limit`.
- The 7B model often repeats its last call. The code asks once more without that tool, and stops if a call is still repeated.
- From the second decision on, the model first writes what is `missing`. If it finishes without any lookup, the code searches first.
- Greetings get a fixed text, so the model cannot give an answer without a source there.
- Calculator (`app/calculator.py`) walks the syntax tree and allows only arithmetic, with size limits. Decimal commas are rejected, because `1,000` is ambiguous.
- System text, question and results come first in every prompt and the task last, so Ollama can reuse what it already read.

**To watch**
- "What is tokenization?" was answered in French, copied from the slide: the model does not always follow the question's language.
- Arithmetic done by the model itself is not detected if the answer also cites a document. It happened once before the repeat fix.
- No conversation memory: each question is independent. Decide in step 5 or 6 if follow-up questions are needed.
- Token counts are not collected yet; step 5 needs them from both the decisions and the answer.

### 2026-12-30, step 5
**Run:** `.venv\Scripts\python -m app.api`, then open `http://127.0.0.1:8000/docs`. Docker Desktop and the `qdrant` container must be running (`docker start qdrant`; it can take some seconds to answer). Stop with Ctrl+C.

**Results:** 64 unit tests pass (12 new for the API). Live: `/docs` and `/health` 200; `/ingest` added 0, total 100 (8.8 s); 3 chats correct: search 30.7 s right after ingestion (2556 + 78 tokens), calculator 4.8 s (877 + 59), refusal 9.9 s (2845 + 48). With Ollama and Qdrant unreachable: `/health`, `/chat` and `/ingest` return 503 with a message.

**Decisions**
- Token counts come from LangChain's `UsageMetadataCallbackHandler`, passed through `ask(..., callbacks=[...])`. They add up every decision and the answer. Embedding tokens are not counted.
- One chat or ingestion at a time (a lock), because the GPU is small. Others wait, and `latency_ms` includes that wait. `/health` does not wait.
- Errors: 422 bad question, 409 nothing indexed or empty folder, 503 Ollama or Qdrant problem.
- Logs go to the console: one line per request, one per chat (tools, sources, tokens), and the agent's decisions. The agent also logs the question text.
- The API listens on 127.0.0.1 only and has no login. Host and port are fixed in `main()`; step 9 (Docker) needs `0.0.0.0` inside the container, e.g. `uvicorn app.api:app --host 0.0.0.0`.

**To watch**
- `/ingest` loads `bge-m3` on the GPU even when nothing changed, so the next question may be slower while Qwen reloads.
- `/health` takes about 2.3 s, with or without a chat running. Not investigated; possibly `localhost` trying IPv6 first on Windows.
- Step 6 needs an upload endpoint (check the file name and type, needs the `python-multipart` package), and a decision on follow-up questions: `/chat` has no memory.

### 2026-12-30, step 6
**Run:** two terminals: `.venv\Scripts\python -m app.api`, then `.venv\Scripts\python -m streamlit run ui/streamlit_app.py`, and open `http://127.0.0.1:8501`. Use `python -m streamlit` (not `streamlit` alone), so the page can import `app.config`. Check, with the API running: `.venv\Scripts\python -m scripts.check_ui`.

**Results:** 83 unit tests pass. Live check OK: the page code (run by Streamlit's `AppTest`) uploaded a file with an invented fact (1 chunk, total 101), then answered the question about it with the right number and source (24.6 s, 2163 + 68 tokens). The test file was removed, total back to 100. The Streamlit server also started and answered its health check. The page was not looked at in a real browser.

**User decision:** no conversation memory. Each question is independent, and the page says so.

**Decisions**
- New endpoint `POST /upload`: saves one file in `data/docs` and indexes it. PDF, TXT, MD only, `MAX_UPLOAD_MB` (20). It never replaces an existing file (409). If the file cannot be read or indexing fails, the new file is removed again.
- Only the file name is kept, never a folder. Names are checked with `ntpath.isreserved`, which needs Python 3.13 (matters for the Docker image in step 9).
- `API_URL` and `MAX_UPLOAD_MB` are new settings. `.streamlit/config.toml` limits the page to this computer and turns off usage statistics. Docker (step 9) must override the address.

**To watch**
- An upload during a long answer waits for it to finish (same lock).
- The page has no way to delete a document: remove it from `data/docs`, then call `/ingest`.
- Uploads pass through the temp folder, which is on C: (almost full). Fine for small files.

### 2026-12-31, step 7
**Use a hosted model:** in `.env`, set `CHAT_PROVIDER=hosted`, `HOSTED_BASE_URL`, `HOSTED_MODEL`, `HOSTED_API_KEY` and the two prices (see `.env.example`), then restart the API. Back to local: `CHAT_PROVIDER=ollama`.

**Results:** 95 unit tests pass. Local mode: `scripts.check_ui` OK (28.6 s, 2163 + 68 tokens, cost 0). **Hosted mode is UNTESTED with a real provider** (no key given). Its code was run against Ollama's OpenAI-compatible address (`http://localhost:11434/v1`, dummy key, invented prices 1 and 2): calculator and search questions both worked, tokens were counted and the cost was right. The page was also driven in a real browser (headless Edge, local mode): a calculator question typed in the chat box showed the answer, source, time, tokens and $0. Upload was not tried in the browser, only through `check_ui`.

**Decisions**
- Hosted mode uses `langchain-openai` for any OpenAI-compatible API. The agent needs JSON schema output, so the provider and model must support it. LangChain recommends its provider-specific packages for non-OpenAI providers; not used here, to keep one integration.
- Only the chat model changes. Embeddings stay on `bge-m3`, so Qdrant and Ollama are needed in both modes.
- `/chat` also returns `model` and `cost_usd`: 0 for local, null ("cost unknown") if a hosted price is missing. Prices are USD per million tokens and are never guessed.
- A missing key or model stops the API at startup with a clear message. Provider errors return 503, and logs keep only the error type and status, since the message can contain part of the key.

**To watch**
- In hosted mode, questions and document excerpts leave the PC. A search question used about 2200 to 3800 input tokens here.
- `/health` does not check the hosted model; a wrong key shows up on the first question.
- Some providers may refuse `max_completion_tokens` (sent by the client) or `temperature=0`; reasoning models may need more than the 600 output tokens set in `make_llm`.
- Cost ignores cached-token discounts, and failed requests are not counted.

### 2026-12-31, step 8
**Run:** `.venv\Scripts\python -m pip install -r requirements-eval.txt`, then `.venv\Scripts\python -m eval.run_eval` (about 30 minutes; it saves after each result and resumes). `--check-judge` tests the judge, `--only 11 14` runs some questions. If a question or reference is corrected, only what depends on it runs again.

**Results** (`eval/results/summary.md`; 13 questions with an answer in the documents, 3 without; the user approved the questions):

| | chunks of 1000 | chunks of 400 |
|---|---|---|
| Answered / expected page cited | 13/13, 13/13 | 13/13, 13/13 |
| Correct refusals | 3/3 | 3/3 |
| Faithfulness | 0.92 | 0.90 |
| Answer relevancy | 0.61 | 0.58 |
| Context precision | 0.84 | 0.75 |
| Context recall | 1.00 | 0.98 |
| Latency, median / max | 10.3 / 17.5 s | 8.8 / 17.7 s |

**Found by reading all 32 answers (the scores above do not show it):**
- 400 gave only 3 of the 6 drawbacks of k-NN (question 9): the slide was cut. 1000 gave all 6.
- Both sizes give a wrong min-max formula (question 10): PDF extraction loses the fraction. "Answered 13/13" therefore does not mean 13 correct answers.
- Questions 5 and 9 are in English but were answered in French.

**Decision:** keep 1000 characters. It is a bit slower but gave the complete answer. The score differences are small and come from one run of 13 questions, so they prove little alone.

**How far to trust it**
- The same 7B model answers and judges. It ranked a clearly good case above a clearly bad one for all 4 metrics (`judge_check.json`), but some scores are wrong: question 7 is correct and got 0 for relevancy; question 11 cites the right page and got 0 for context precision.
- The questions are close to the wording of the slides. Real questions may be harder.

**Technical**
- RAGAS is only in `requirements-eval.txt`, so the app (and its Docker image) does not need it. The judge calls Ollama's own API with an 8192 context, because the OpenAI-style address cannot set it and long prompts could be cut.
- `AgentAnswer` now also returns `evidence` (the excerpts), used only by the evaluation.
- Two new Qdrant collections: `genai_assistant_eval_1000` and `genai_assistant_eval_400`. They can be deleted (ask first); a new run creates them again.

**Ideas, not done:** make the answer follow the question's language; read formulas from the PDFs correctly.

### 2026-12-31, step 9
**Run:** Ollama running, `docker start qdrant`, then `docker compose up -d --build`. Page: `http://127.0.0.1:8501`. Logs: `docker compose logs -f api`. Stop: `docker compose down`. Do not run `python -m app.api` at the same time: same ports.

**Results:** 100 unit tests pass. In the containers: `/health` ok; `/ingest` added 0 (total 100), so the index is shared with the version without Docker; a question asked through the page inside the `ui` container gave the right answer and page (49.8 s, first question after ingestion); `scripts.check_ui` against the API container uploaded a file and answered from it (20.8 s), then removed it.

**Decisions**
- One image (`genai-assistant`, about 1 GB on disk), two containers. Ollama and Qdrant stay outside, reached through `host.docker.internal`. Ollama listens on 127.0.0.1 only and Docker Desktop still reaches it; on Linux it would have to listen on another address.
- `data/docs` is mounted, so uploads are saved in the project folder.
- `.dockerignore` lets in only the needed files, so `.env` and the documents are not in the image. Compose passes `.env` to the API at start if it exists.
- New setting `API_HOST` (127.0.0.1; 0.0.0.0 only in the container). Ports are published on this computer only, because there is no login. The containers do not run as root.
- The API health check runs every 60 s and also turns "unhealthy" when Ollama or Qdrant is down.

**To watch**
- C: had only 186 MB free at the end of this step.
- After changing code or `requirements.txt`, use `--build` again.
