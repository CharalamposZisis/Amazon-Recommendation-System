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
EXAMPLES = ["Θέλω ασύρματα ακουστικά για τρέξιμο που δεν πέφτουν",
            "iphone 13 case without magnet",
            "Ψάχνω δώρο"]

st.set_page_config(page_title="Βοηθός αναζήτησης προϊόντων", page_icon="🛒", layout="centered")


@st.cache_resource(show_spinner="Φόρτωση μοντέλου και καταλόγου (3–5 λεπτά την πρώτη φορά)…")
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
        "Προϊόν": df["product_title"].str.slice(0, 90),
        "Brand": df["product_brand"].fillna(""),
        "Ετικέτα": df["label"].map(LABEL_NAMES),
        "P(Exact)": df["p_E"].round(2),
        "Amazon": "https://www.amazon.com/dp/" + df["product_id"],
    }
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Amazon": st.column_config.LinkColumn("Amazon", display_text="άνοιγμα")})
    if details:
        u = turn.understanding
        with st.expander("Πώς βρέθηκαν"):
            st.markdown(
                f"- **Αναζήτηση για κατάταξη:** `{u['query']}`\n"
                f"- **Λέξεις-κλειδιά (BM25):** `{u['keywords']}`\n"
                f"- **Δεν ελέγχονται από τον κατάλογο:** {u['unsupported'] or '—'}\n"
                f"- **Υποψήφια από BM25:** {turn.n_candidates} → κατάταξη με το QLoRA μοντέλο\n"
                f"- **Χρόνος:** " + " · ".join(f"{k} {v:.1f}s" for k, v in turn.seconds.items()))


if "messages" not in st.session_state:
    reset()

with st.sidebar:
    st.header("Ρυθμίσεις")
    n_candidates = st.slider("Υποψήφια από BM25", 10, 60, 30, step=5,
                             help="Περισσότερα = καλύτερη κάλυψη, πιο αργή απάντηση")
    top_k = st.slider("Προϊόντα στην απάντηση", 1, 10, 5)
    details = st.toggle("Εμφάνιση λεπτομερειών", value=True)
    st.button("Νέα συζήτηση", on_click=reset, use_container_width=True)
    st.caption("Κατάλογος: Amazon ESCI (small, us). Δεν υπάρχουν τιμές, αξιολογήσεις ή διαθεσιμότητα.")

st.title("🛒 Βοηθός αναζήτησης προϊόντων")
st.caption("Qwen 2.5 7B + QLoRA · BM25 → κατάταξη E/S/C/I → εξήγηση")

assistant = get_assistant()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_products(m.get("turn"), details)

prompt = st.chat_input("Τι ψάχνεις;")
if not st.session_state.messages and not prompt:
    st.markdown("**Παραδείγματα:**")
    for ex in EXAMPLES:
        if st.button(ex):
            prompt = ex

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Ψάχνω και ταξινομώ τα προϊόντα…"):
            turn = assistant.respond(prompt, history, st.session_state.state, n_candidates, top_k)
        st.markdown(turn.reply)
        show_products(turn, details)
    st.session_state.messages.append({"role": "assistant", "content": turn.reply, "turn": turn})
