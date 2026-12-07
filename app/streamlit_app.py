"""Chat interface του ψηφιακού βοηθού (Streamlit). Όλη η λογική είναι στο src/assistant.py.

Εκτέλεση (GPU· Colab, βλ. notebooks/colab_04_assistant.ipynb):
    streamlit run app/streamlit_app.py
Ρυθμίσεις: configs/assistant.yaml (ή η μεταβλητή περιβάλλοντος ASSISTANT_CONFIG).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.assistant import LABEL_NAMES, load_assistant  # noqa: E402

CONFIG = os.environ.get("ASSISTANT_CONFIG", "configs/assistant.yaml")
EXAMPLES = ["Wireless earbuds for running that don't fall out",
            "iphone 13 case without magnet",
            "I'm looking for a gift"]

st.set_page_config(page_title="Product search assistant", page_icon="🛒", layout="centered")


@st.cache_resource(show_spinner="Loading model and catalogue (3–5 minutes the first time)…")
def get_assistant():
    return load_assistant(CONFIG)


def reset():
    st.session_state.messages = []
    st.session_state.state = {}


def show_products(turn, details):
    if turn is None or not len(turn.products):
        return
    df = turn.products
    table = {
        "#": range(1, len(df) + 1),
        "Product": df["product_title"].str.slice(0, 90),
        "Brand": df["product_brand"].fillna(""),
        "Label": df["label"].map(LABEL_NAMES),
        "P(Exact)": df["p_E"].round(2),
        "Amazon": "https://www.amazon.com/dp/" + df["product_id"],
    }
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Amazon": st.column_config.LinkColumn("Amazon", display_text="open")})
    if details:
        u = turn.understanding
        with st.expander("How they were found"):
            st.markdown(
                f"- **Query for ranking:** `{u['query']}`\n"
                f"- **Keywords (BM25):** `{u['keywords']}`\n"
                f"- **Not checkable from the catalogue:** {u['unsupported'] or '—'}\n"
                f"- **BM25 candidates:** {turn.n_candidates} → ranked by the QLoRA model\n"
                f"- **Time:** " + " · ".join(f"{k} {v:.1f}s" for k, v in turn.seconds.items()))


if "messages" not in st.session_state:
    reset()

with st.sidebar:
    st.header("Settings")
    n_candidates = st.slider("BM25 candidates", 10, 60, 30, step=5,
                             help="More = better coverage, slower answer")
    top_k = st.slider("Products in the answer", 1, 10, 5)
    details = st.toggle("Show details", value=True)
    st.button("New conversation", on_click=reset, use_container_width=True)
    st.caption("Catalogue: Amazon ESCI (small, US). No prices, ratings or availability.")

st.title("🛒 Product search assistant")
st.caption("Qwen 2.5 7B + QLoRA · BM25 → E/S/C/I ranking → explanation")

assistant = get_assistant()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_products(m.get("turn"), details)

prompt = st.chat_input("What are you looking for?")
if not st.session_state.messages and not prompt:
    st.markdown("**Examples:**")
    for ex in EXAMPLES:
        if st.button(ex):
            prompt = ex

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching and ranking products…"):
            turn = assistant.respond(prompt, history, st.session_state.state, n_candidates, top_k)
        st.markdown(turn.reply)
        show_products(turn, details)
    st.session_state.messages.append({"role": "assistant", "content": turn.reply, "turn": turn})
