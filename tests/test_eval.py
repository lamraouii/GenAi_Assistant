"""Evaluation helpers. No model is called."""
import json

import pytest

pytest.importorskip("ragas")  # only installed with requirements-eval.txt
from eval import run_eval as ev  # noqa: E402

QUESTION = {"id": 1, "question": "Q ?", "reference": "R", "file": "a.pdf", "pages": [2]}


def row(**changes):
    base = {"id": 1, "chunk_size": 1000, "question": "Q ?", "reference": "R", "answer": "A [1].",
            "found": True, "sources": ["[1] a.pdf, page 2"], "tools": [], "latency_s": 2.0,
            "contexts": [{"label": "a.pdf, page 2", "text": "t"}],
            "scores": {m: 1.0 for m in ev.METRICS}, "judge_errors": {}} | changes
    return base | ev.page_checks(base, QUESTION)


def test_questions_file_is_complete():
    questions = ev.load_questions()
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert bool(q["reference"]) == bool(q["file"]) == bool(q["pages"])


def test_page_checks():
    assert (row()["page_retrieved"], row()["page_cited"]) == (True, True)
    assert row(sources=["[1] a.pdf, page 20"])["page_cited"] is False


def test_corrections_only_drop_what_depends_on_them():
    kept = row()
    assert ev.reusable(kept, QUESTION | {"reference": "new"})
    assert set(kept["scores"]) == {"faithfulness", "answer_relevancy"} and kept["reference"] == "new"
    assert not ev.reusable(row(), QUESTION | {"question": "other"})
    assert not ev.reusable(row(error="boom"), QUESTION)


def test_summary_counts_failures():
    text = ev.summarize([row(), row(id=2, found=False, sources=[], scores={}, error="Timeout: x"),
                         row(id=3, scores={"faithfulness": 0.0}, judge_errors={"context_recall": "cut"})])
    assert "| 2/3 | 0/0 |" in text and "0.50 (n=2)" in text and "| 1 / 1 |" in text
    assert "question 2: Timeout: x" in text and "faithfulness = 0.0" in text


def test_citation_marks_are_not_judged():
    assert ev.metric_inputs("faithfulness", row(answer="A [1]. B [1, 2]."))["response"] == "A. B."
    json.dumps(row())
