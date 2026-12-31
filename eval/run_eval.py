"""Step 8: run the questions through the real agent for two chunk sizes, then score the answers.

Run from the project root (pip install -r requirements-eval.txt first):
    .venv\\Scripts\\python -m eval.run_eval                 everything, resumes where it stopped
    .venv\\Scripts\\python -m eval.run_eval --only 11 14    some questions
    .venv\\Scripts\\python -m eval.run_eval --check-judge   does the judge tell good from bad?

Everything runs one request at a time. Each result is saved at once in eval/results/results.json.
If you correct a question or a reference in questions.jsonl, only what depends on it runs again.
"""
import argparse
import asyncio
import json
import math
import re
import statistics
import time
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from ollama import Client
from qdrant_client import QdrantClient
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from app import config
from app.agent import ask, build_agent
from app.ingest import ingest
from app.retriever import make_embedder, make_llm

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "results.json"
SUMMARY = HERE / "results" / "summary.md"
SIZES = {1000: 150, 400: 60}  # chunk size: overlap, the same proportion for both
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
JUDGE_CTX, JUDGE_OUTPUT = 8192, 1500


class LocalJudge(InstructorBaseRagasLLM):
    """RAGAS judge on Ollama's own API: its OpenAI-style address cannot set the context size, so
    long prompts would be cut without any warning."""

    def __init__(self):
        self.client = Client(host=config.OLLAMA_BASE_URL, timeout=300)

    def generate(self, prompt, response_model):
        reply = self.client.chat(
            model=config.CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=response_model.model_json_schema(),
            options={"temperature": 0, "num_ctx": JUDGE_CTX, "num_predict": JUDGE_OUTPUT},
        )
        if reply.done_reason != "stop":
            raise RuntimeError(f"judge reply cut off ({reply.done_reason})")
        if (reply.prompt_eval_count or 0) > JUDGE_CTX - JUDGE_OUTPUT:
            raise RuntimeError("judge prompt too long")
        return response_model.model_validate_json(reply.message.content)

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


class LocalEmbeddings(BaseRagasEmbedding):
    def __init__(self):
        super().__init__()
        self.model = make_embedder()

    def embed_text(self, text, **kwargs):
        return self.model.embed_query(text)

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


def make_metrics() -> dict:
    judge = LocalJudge()
    return {
        "faithfulness": Faithfulness(llm=judge),
        # strictness 1: at temperature 0, asking several times gives the same question
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=LocalEmbeddings(), strictness=1),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }


def metric_inputs(name: str, row: dict) -> dict:
    inputs = {"user_input": row["question"]}
    if name in ("faithfulness", "answer_relevancy"):
        inputs["response"] = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", row["answer"])  # no [1] marks
    else:
        inputs["reference"] = row["reference"]
    if name != "answer_relevancy":
        inputs["retrieved_contexts"] = [c["text"] for c in row["contexts"]]
    return inputs


def load_questions() -> list[dict]:
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_results() -> list[dict]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []


def save(rows: list[dict]) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    rows.sort(key=lambda r: (-r["chunk_size"], r["id"]))
    part = RESULTS.with_suffix(".part")
    part.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(RESULTS)


def reusable(row: dict, question: dict) -> bool:
    """Keep a saved answer unless the question changed. A new reference only drops its scores."""
    if row["question"] != question["question"] or row.get("error"):
        return False
    if row["reference"] != question["reference"]:
        for name in ("context_precision", "context_recall"):
            row["scores"].pop(name, None)
    row.update(reference=question["reference"], **page_checks(row, question))
    return True


def page_checks(row: dict, question: dict) -> dict:
    """Checks that need no judge: is an expected page among the excerpts, and among the sources?"""
    wanted = [f"{question['file']}, page {p}" for p in question["pages"]]
    return {
        "answerable": bool(wanted),
        "page_retrieved": any(c["label"] in wanted for c in row["contexts"]) if wanted else None,
        "page_cited": any(s.split("] ", 1)[1] in wanted for s in row["sources"]) if wanted else None,
    }


def answer_question(agent, question: dict, size: int) -> dict:
    row = {"id": question["id"], "chunk_size": size, "question": question["question"],
           "reference": question["reference"], "answer": "", "found": False, "sources": [],
           "tools": [], "contexts": [], "scores": {}, "judge_errors": {}}
    start = time.perf_counter()
    try:
        result = ask(agent, question["question"])
        row.update(answer=result.text, found=result.found, sources=result.sources,
                   tools=[list(t) for t in result.tools], contexts=result.evidence)
    except Exception as exc:  # a failure is a result too
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["latency_s"] = round(time.perf_counter() - start, 1)
    return row | page_checks(row, question)


def collect_answers(questions: list[dict], rows: list[dict]) -> None:
    client = QdrantClient(url=config.QDRANT_URL, timeout=30)
    saved = {(r["chunk_size"], r["id"]): r for r in rows}
    for size, overlap in SIZES.items():
        todo = [q for q in questions
                if not ((r := saved.get((size, q["id"]))) and reusable(r, q))]
        if not todo:
            continue
        config.CHUNK_SIZE, config.CHUNK_OVERLAP = size, overlap
        config.COLLECTION = f"genai_assistant_eval_{size}"  # never the app's own collection
        report = ingest(client, OllamaEmbeddings(
            model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL), config.DOCS_DIR)
        if report["errors"]:
            raise RuntimeError(f"ingestion failed: {report['errors']}")
        print(f"chunk size {size}: {report['total']} chunks", flush=True)
        agent = build_agent(client, make_embedder(), make_llm())
        agent.invoke({"question": "Bonjour", "calls": [], "evidence": [], "errors": []})  # load the models
        for question in todo:
            row = answer_question(agent, question, size)
            rows[:] = [r for r in rows if (r["chunk_size"], r["id"]) != (size, question["id"])] + [row]
            save(rows)
            print(f"  {size} q{row['id']}: {row['latency_s']} s, found={row['found']}, "
                  f"page cited={row['page_cited']} {row.get('error', '')}", flush=True)


async def score(metric, inputs: dict) -> float:
    value = (await metric.ascore(**inputs)).value
    if value is None or math.isnan(value):
        raise RuntimeError("the judge gave no score")
    return round(float(value), 3)


def judge_answers(ids: set[int], rows: list[dict]) -> None:
    metrics = make_metrics()
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["id"] not in ids or not row["answerable"] or not row["contexts"]:
            continue
        for name in METRICS:
            if name in row["scores"] or (not row["found"] and not name.startswith("context")):
                continue  # already scored, or the assistant refused so there is no answer to judge
            row["judge_errors"].pop(name, None)
            start = time.perf_counter()
            try:
                row["scores"][name] = asyncio.run(score(metrics[name], metric_inputs(name, row)))
            except Exception as exc:
                row["judge_errors"][name] = f"{type(exc).__name__}: {str(exc)[:200]}"
            save(rows)
            print(f"  judge {row['chunk_size']} q{row['id']} {name}: "
                  f"{row['scores'].get(name, row['judge_errors'].get(name))} "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)


def summarize(rows: list[dict]) -> str:
    def share(items, key):
        return f"{sum(bool(r[key]) for r in items)}/{len(items)}"

    columns = []
    for size in SIZES:
        mine = [r for r in rows if r["chunk_size"] == size]
        known = [r for r in mine if r["answerable"]]
        unknown = [r for r in mine if not r["answerable"]]
        column = {
            "Questions with an answer in the documents: answered": share(known, "found"),
            "Expected page among the excerpts": share(known, "page_retrieved"),
            "Expected page cited": share(known, "page_cited"),
            "Questions without an answer: refused":
                f"{sum(not r['found'] and not r.get('error') for r in unknown)}/{len(unknown)}",
        }
        for name in METRICS:
            values = [r["scores"][name] for r in known if name in r["scores"]]
            column[f"RAGAS {name}"] = f"{statistics.mean(values):.2f} (n={len(values)})" if values else "-"
        times = [r["latency_s"] for r in mine]
        column["Latency, median / max"] = f"{statistics.median(times):.1f} / {max(times):.1f} s" if times else "-"
        column["Errors: answers / judge"] = (
            f"{sum('error' in r for r in mine)} / {sum(len(r['judge_errors']) for r in mine)}")
        columns.append(column)
    lines = ["| | " + " | ".join(f"chunks of {s}" for s in SIZES) + " |", "|---" * (len(SIZES) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(c[k] for c in columns) + " |" for k in columns[0]]
    lines += ["", "## Problems", ""]
    for r in rows:
        issues = [r["error"]] if r.get("error") else []
        if r["answerable"] and not r["found"]:
            issues.append("refused although the answer is in the documents")
        if r["answerable"] and r["found"] and not r["page_cited"]:
            issues.append("expected page not cited" + ("" if r["page_retrieved"] else " (nor retrieved)"))
        if not r["answerable"] and r["found"]:
            issues.append("answered although the documents have no answer")
        issues += [f"{k} = {v}" for k, v in r["scores"].items() if v < 0.5]
        issues += [f"{k}: {v}" for k, v in r["judge_errors"].items()]
        if issues:
            lines.append(f"- {r['chunk_size']}, question {r['id']}: " + "; ".join(issues))
    return "\n".join(lines) + "\n"


def check_judge() -> None:
    """Score one clearly good and one clearly bad case per metric. The good one must win."""
    text = ("Stop words : mots grammaticaux très fréquents (le, de, et, un), environ 150 dans les "
            "listes NLTK/spaCy en français. Nuisibles pour la traduction.")
    other = "On considère deux espèces, les crocodiles et les alligators."
    base = {"question": "Combien de stop words y a-t-il dans les listes françaises ?",
            "reference": "Environ 150.", "answer": "Il y a environ 150 stop words en français.",
            "contexts": [{"text": text}, {"text": other}]}
    bad = {
        "faithfulness": {"answer": "Il y a 9000 stop words, inventés par Einstein en 1905."},
        "answer_relevancy": {"answer": "Les crocodiles ont une gueule plus large que les alligators."},
        "context_precision": {"contexts": [{"text": other}, {"text": text}]},
        "context_recall": {"contexts": [{"text": other}]},
    }
    results = {}
    for name, metric in make_metrics().items():
        good_score = asyncio.run(score(metric, metric_inputs(name, base)))
        bad_score = asyncio.run(score(metric, metric_inputs(name, base | bad[name])))
        results[name] = {"good": good_score, "bad": bad_score}
        print(f"{'OK  ' if good_score > bad_score else 'FAIL'} {name}: good={good_score} bad={bad_score}", flush=True)
    (HERE / "results" / "judge_check.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="+", help="question ids")
    parser.add_argument("--check-judge", action="store_true")
    args = parser.parse_args()
    if args.check_judge:
        return check_judge()
    if config.CHAT_PROVIDER != "ollama":
        raise SystemExit("The evaluation is for the local model: set CHAT_PROVIDER=ollama")
    questions = [q for q in load_questions() if not args.only or q["id"] in args.only]
    rows = load_results()
    collect_answers(questions, rows)  # all answers first: the judge needs another context size
    save(rows)
    judge_answers({q["id"] for q in questions}, rows)
    SUMMARY.write_text(
        f"# Evaluation results\n\nAnswers and judge: `{config.CHAT_MODEL}` (local). "
        f"n = answers that could be scored.\n\n{summarize(rows)}", encoding="utf-8")
    print(SUMMARY.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
