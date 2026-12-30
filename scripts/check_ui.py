"""Step 6 check: the real page uploads a file to the real API, then asks about it.

Start the API first, then run from the project root: .venv\\Scripts\\python -m scripts.check_ui
The test file is removed at the end and the index is updated again.
"""
import sys

import httpx
from streamlit.testing.v1 import AppTest

from app import config

NAME = "check_ui_test.md"
TEXT = "# Projet Zéphyrine\n\nLe projet Zéphyrine a été lancé à Agadir. Son budget est de 4731 dirhams et sa responsable est Mme Tazi.\n"


def main() -> int:
    path = config.DOCS_DIR / NAME
    if path.exists():
        print(f"{path} already exists: remove it first")
        return 2
    try:
        page = AppTest.from_file("../ui/streamlit_app.py", default_timeout=300).run()
        page.file_uploader[0].set_value((NAME, TEXT.encode(), "text/markdown"))
        page.button[0].click().run()
        print("upload:", [e.value for e in [*page.success, *page.error]])
        page.chat_input[0].set_value("Quel est le budget du projet Zéphyrine ?").run()
        shown = [e.value for e in [*page.markdown, *page.text, *page.caption, *page.error]]
        print("page:", *shown, sep="\n  ")
        ok = not page.exception and not page.error and "4731" in " ".join(shown) and f"[1] {NAME}" in shown
    finally:
        if path.exists():
            path.unlink()
            report = httpx.post(f"{config.API_URL}/ingest", timeout=300).json()
            print(f"cleanup: removed {report['removed']}, total {report['total']}")
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
