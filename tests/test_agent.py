"""Agent loop and calculator, with a fake chat model (no GPU needed)."""
from types import SimpleNamespace

import pytest
from langchain_core.exceptions import OutputParserException
from qdrant_client import QdrantClient

from app import config
from app.agent import SMALL_TALK, ask, build_agent
from app.calculator import calculate
from app.ingest import ingest
from app.retriever import DONT_KNOW


class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, float("chat" in text), 0.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeLLM:
    """Plays a list of decisions, then gives a fixed reply."""

    def __init__(self, decisions, reply=""):
        self.decisions, self.reply, self.decided = iter(decisions), reply, 0

    def with_structured_output(self, schema, method):
        def invoke(messages):
            self.decided += 1
            decision = next(self.decisions)
            if decision is None:
                raise OutputParserException("cut off")
            extra = {"missing": "x"} if "missing" in schema.model_fields else {}
            return schema(action=decision[0], input=decision[1], **extra)
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        self.prompt = messages[-1][1]
        return SimpleNamespace(content=self.reply)


@pytest.fixture
def client(tmp_path):
    (tmp_path / "chat.txt").write_text("Le chat dort. " * 5, encoding="utf-8")
    client = QdrantClient(":memory:")
    ingest(client, FakeEmbedder(), tmp_path)
    return client


def run(client, llm):
    return ask(build_agent(client, FakeEmbedder(), llm), "Question ?")


def test_search_then_answer(client):
    result = run(client, FakeLLM([("search_documents", "chat"), ("finish", "")], "Il dort [1]."))
    assert result.sources == ["[1] chat.txt"] and result.tools == [("search_documents", "chat")]


def test_calculator_source_shows_the_calculation(client):
    result = run(client, FakeLLM([("calculator", "2*3"), ("finish", "")], "6 [1]"))
    assert result.sources == ["[1] calculator: 2*3 = 6"]


@pytest.mark.parametrize("reply, found", [("Cela fait 7,5.", True), ("Cela fait 17,5.", False)])
def test_exact_calculator_value_counts_as_cited(client, reply, found):
    llm = FakeLLM([("calculator", "15/2"), ("finish", "")], reply)
    assert run(client, llm).found == found


def test_list_documents(client):
    llm = FakeLLM([("list_documents", ""), ("finish", "")], "chat.txt [1]")
    assert run(client, llm).sources == ["[1] list of documents"]
    assert "chat.txt" in llm.prompt


@pytest.mark.parametrize("reply, found", [("Un fichier.", True), ("NO_ANSWER", False), ("", False)])
def test_file_list_alone_needs_no_citation(client, reply, found):
    assert run(client, FakeLLM([("list_documents", ""), ("finish", "")], reply)).found == found


def test_empty_calculation_means_finish(client):
    result = run(client, FakeLLM([("search_documents", "chat"), ("calculator", " ")], "Il dort [1]."))
    assert result.found and result.tools == [("search_documents", "chat")]


def test_small_talk_is_fixed_text(client):
    assert run(client, FakeLLM([("small_talk", "")], "Canberra")).text == SMALL_TALK


def test_finish_without_looking_searches_first(client):
    result = run(client, FakeLLM([("finish", ""), ("finish", "")], "Il dort."))
    assert result.tools == [("search_documents", "Question ?")]
    assert result.text == DONT_KNOW  # no citation


def test_tool_calls_are_limited(client):
    llm = FakeLLM([("calculator", f"{n}+1") for n in range(100)], "ok [1]")
    assert len(run(client, llm).tools) == llm.decided == config.MAX_TOOL_CALLS


def test_repeated_call_stops(client):
    result = run(client, FakeLLM([("calculator", "1+1")] * 100, "2 [1]"))
    assert result.tools == [("calculator", "1+1")]


def test_repeated_call_is_asked_again_without_that_tool(client):
    llm = FakeLLM([("search_documents", "chat"), ("search_documents", "chat"), ("calculator", "4*2"),
                   ("finish", "")], "Il dort [1]. 8 [2] [7]")
    result = run(client, llm)
    assert result.tools == [("search_documents", "chat"), ("calculator", "4*2")]
    assert result.text == "Il dort [1]. 8 [2]"


def test_tool_error_can_be_corrected(client):
    llm = FakeLLM([("calculator", "15% of 2"), ("calculator", "0.15*2"), ("finish", "")], "0.3 [1]")
    assert run(client, llm).sources == ["[1] calculator: 0.15*2 = 0.3"]


def test_only_errors_means_dont_know(client):
    assert not run(client, FakeLLM([("calculator", "1/0"), ("finish", "")], "42 [1]")).found


def test_unreadable_decision_falls_back_to_search(client):
    result = run(client, FakeLLM([None, None], "Il dort [1]."))
    assert result.found and result.tools == [("search_documents", "Question ?")]


@pytest.mark.parametrize("expression, expected", [
    ("(12.5 + 3) * 2", "31"), ("2^10", "1024"), ("-7 // 2", "-4"), ("sqrt(2)", "1.414213562"),
    ("0.1 + 0.2", "0.3"), ("log(e)", "1"),
])
def test_calculator(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize("expression", [
    "__import__('os').system('dir')", "(1).__class__", "open('x')", "9**9**9", "1/0", "sqrt(-1)",
    "(-1)**0.5", "1,5 + 2", "'a' * 3", "True + 1", "", "2 +", "x + 1", "10.0**400", "1" * 201, "exp(9999)",
])
def test_calculator_rejects(expression):
    with pytest.raises(ValueError):
        calculate(expression)
