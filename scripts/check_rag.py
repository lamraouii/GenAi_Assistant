"""Step 3 check: questions with and without an answer in the course PDFs.

Run from the project root: .venv\\Scripts\\python -m scripts.check_rag
It checks the cited page and the refusals. Read the answers yourself to judge the content.
"""
import sys
import time

from qdrant_client import QdrantClient

from app import config
from app.retriever import answer, make_embedder, make_llm

KNN, REG, NLP = "Chapitre5_KNN.pdf", "Chapitre3_Régression_Linéaire.pdf", "NLP classique_partie_1.pdf"
QUESTIONS = [  # (question, expected source, or None when the documents don't have the answer)
    ("Que se passe-t-il si k est trop petit ou trop grand dans k-NN ?", f"{KNN}, page 14"),
    ("Quels sont les quatre niveaux d'ambiguïté ?", f"{NLP}, page 11"),
    ("What is gradient descent used for?", f"{REG}, page 14"),
    ("Quelle est la capitale de l'Australie ?", None),
    ("Comment fonctionne le mécanisme d'attention d'un Transformer ?", None),
    ("Who invented the k-NN algorithm, and in which year?", None),
]


def main() -> int:
    client = QdrantClient(url=config.QDRANT_URL, timeout=30)
    embedder, llm = make_embedder(), make_llm()
    passed = 0
    for question, expected in QUESTIONS:
        start = time.perf_counter()
        result = answer(question, client, embedder, llm)
        if expected is None:
            ok = not result.found
        else:
            ok = any(s.split("] ", 1)[1] == expected for s in result.sources)
        passed += ok
        print(f"[{'OK' if ok else 'FAIL'}] {question} ({time.perf_counter() - start:.1f}s)")
        print(f"  {result.text}\n  sources: {result.sources}\n")
    print(f"{passed}/{len(QUESTIONS)} passed")
    return 0 if passed == len(QUESTIONS) else 1


if __name__ == "__main__":
    sys.exit(main())
