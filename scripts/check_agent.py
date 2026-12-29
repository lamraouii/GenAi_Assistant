"""Step 4 check: does the agent pick the right tool for each kind of question?

Run from the project root: .venv\\Scripts\\python -m scripts.check_agent
Add question numbers to run only those, for example: -m scripts.check_agent 2 6
"""
import logging
import sys
import time

from qdrant_client import QdrantClient

from app import config
from app.agent import SMALL_TALK, ask, build_agent
from app.retriever import make_embedder, make_llm

# (question, exact set of tools expected, text expected in answer or sources, answer expected?)
QUESTIONS = [
    ("Que se passe-t-il si k est trop petit dans k-NN ?", {"search_documents"}, "Chapitre5_KNN.pdf, page 14", True),
    ("Combien font 17,5 % de 2480 ?", {"calculator"}, "434", True),
    ("Which documents do you have?", {"list_documents"}, "Chapitre5_KNN.pdf", True),
    ("Bonjour !", set(), SMALL_TALK, True),
    ("Quelle est la capitale de l'Australie ?", {"search_documents"}, "", False),
    ("Combien y a-t-il de niveaux d'ambiguïté en NLP selon le cours, et combien font ce nombre fois 12.5 ?",
     {"search_documents", "calculator"}, "50", True),
    ("Combien de fichiers as-tu ?", {"list_documents"}, "3", True),
    ("What is tokenization?", {"search_documents"}, "NLP classique_partie_1.pdf, page 20", True),
]


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="  %(name)s | %(message)s", stream=sys.stdout)
    logging.getLogger("agent").setLevel(logging.INFO)
    agent = build_agent(QdrantClient(url=config.QDRANT_URL, timeout=30), make_embedder(), make_llm())
    chosen = [QUESTIONS[int(n) - 1] for n in sys.argv[1:]] or QUESTIONS
    passed = 0
    for question, tools, expected, found in chosen:
        start = time.perf_counter()
        result = ask(agent, question)
        used = {tool for tool, _ in result.tools}
        ok = used == tools and result.found == found and expected in "\n".join([result.text, *result.sources])
        passed += ok
        print(f"[{'OK' if ok else 'FAIL'}] {question} ({time.perf_counter() - start:.1f}s)")
        print(f"  {result.text}\n  sources: {result.sources}\n", flush=True)
    print(f"{passed}/{len(chosen)} passed")
    return 0 if passed == len(chosen) else 1


if __name__ == "__main__":
    sys.exit(main())
