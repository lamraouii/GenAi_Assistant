"""Chat interface. It only talks to the API, never to the models or to Qdrant.

Start the API first, then run from the project root:
.venv\\Scripts\\python -m streamlit run ui/streamlit_app.py
"""
import httpx
import streamlit as st

from app import config


def call_api(path: str, timeout: float, **kwargs) -> tuple[dict | None, str]:
    """POST to the API. Returns (result, "") or (None, error message)."""
    try:
        response = httpx.post(f"{config.API_URL}{path}", timeout=timeout, **kwargs)
    except httpx.TimeoutException:
        return None, "The API took too long to answer."
    except httpx.TransportError:
        return None, f"The API is not reachable at {config.API_URL}. Start it with: python -m app.api"
    if response.is_success:
        return response.json(), ""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError):
        detail = response.text
    return None, detail if isinstance(detail, str) else f"Request refused ({response.status_code})."


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            return
        st.markdown(message["text"])
        result = message.get("result")
        if not result:
            return
        if result["sources"]:
            st.markdown("**Sources**")
            for source in result["sources"]:
                st.text(source)  # plain text: * and _ in names or calculations stay visible
        tools = ", ".join(call["tool"] for call in result["tools"]) or "none"
        tokens = result["tokens"]
        cost = result["cost_usd"]
        price = "cost unknown (no price set)" if cost is None else f"\\${cost:.5f}" if cost else "\\$0"
        st.caption(
            f"{result['latency_ms'] / 1000:.1f} s · {tokens['input']} tokens in, "
            f"{tokens['output']} out · {price} · tools: {tools} · {result['model']}"
        )


st.set_page_config(page_title="GenAI Assistant", page_icon="💬")
st.title("GenAI Assistant")
st.caption("Answers come from your documents. Each question is independent: earlier messages are not remembered.")
messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("Documents")
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Add a document", type=["pdf", "txt", "md"], max_upload_size=config.MAX_UPLOAD_MB)
        sent = st.form_submit_button("Upload and index")
    if sent and file is None:
        st.warning("Choose a file first.")
    elif sent:
        with st.spinner("Indexing..."):
            report, error = call_api("/upload", 600, files={"file": (file.name, file.getvalue())})
        if error:
            st.error(error)
        else:
            st.success(f"{file.name}: {report['added']} chunks added, {report['total']} in total.")

for message in messages:
    show(message)

if question := st.chat_input("Ask a question about your documents", max_chars=1000):
    messages.append({"role": "user", "text": question})
    show(messages[-1])
    with st.spinner("Thinking..."):
        result, error = call_api("/chat", 300, json={"question": question})
    messages.append({"role": "assistant", "error": error} if error else
                    {"role": "assistant", "text": result["answer"], "result": result})
    show(messages[-1])
