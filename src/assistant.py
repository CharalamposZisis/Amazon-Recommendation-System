"""Ψηφιακός βοηθός αναζήτησης προϊόντων σε μορφή συνομιλίας (chat).

Κάθε μήνυμα του χρήστη περνά από 4 βήματα:
1. Κατανόηση (LLM χωρίς adapter): το αίτημα γίνεται αγγλική αναζήτηση σε δύο εκδοχές:
   `query` (πλήρες, με αρνήσεις και προδιαγραφές, για την κατάταξη) και `keywords` (χωρίς τις λέξεις
   που αρνείται ο χρήστης, για το BM25). Αν το αίτημα είναι πολύ ασαφές, κάνει διευκρινιστική ερώτηση.
2. Ανάκτηση: BM25 στον κατάλογο του ESCI small-us (~482k προϊόντα) → n_candidates υποψήφια.
3. Κατάταξη (LLM με τον QLoRA adapter): το ίδιο prompt, ο ίδιος τρόπος ανάγνωσης P(E,S,C,I) και τα
   ίδια calibration offsets με το αξιολογημένο μοντέλο llm_qlora_qwen7b_calibrated.
   score = P(E) + 0.1 P(S) + 0.01 P(C), όπως στην αξιολόγηση.
4. Εξήγηση (LLM χωρίς adapter): σύντομη απάντηση στη γλώσσα του χρήστη, μόνο από τα στοιχεία των
   προϊόντων (χωρίς τιμές/αξιολογήσεις, που δεν υπάρχουν στο ESCI).

Ένα μόνο μοντέλο 7B στη μνήμη: ο adapter ενεργοποιείται μόνο για την κατάταξη.
Κάθε γύρος γράφεται (προαιρετικά) σε jsonl για την αξιολόγηση faithfulness των εξηγήσεων.

Χρήση (GPU· Colab):
    python -m src.assistant --config configs/assistant.yaml --message "wireless earbuds for running" \
        --message "και να είναι αδιάβροχα"
Το chat interface είναι το app/streamlit_app.py.
"""
import argparse
import contextlib
import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.baselines import BM25, ROOT, TEXT_FIELDS, load_config, product_text
from src.evaluate import LABELS
from src.llm_rag import build_prompt, clip

GAIN = np.array([1.0, 0.1, 0.01, 0.0])  # ίδια gains με το nDCG (src/evaluate.py)
LABEL_NAMES = {"E": "Exact", "S": "Substitute", "C": "Complement", "I": "Irrelevant"}

UNDERSTAND_SYSTEM = """You are the query-understanding step of an Amazon product search assistant.
Read the conversation and the user's new message, and return ONLY a JSON object with these keys:
"action": "search" or "clarify",
"query": the complete shopping request as a short English Amazon search query, keeping specifications and negations (e.g. "iphone 13 case without magnet"),
"keywords": the same words as "query" for keyword search; keep everything the user wants and remove ONLY what the user does NOT want
  (e.g. "wireless earbuds for running" -> "wireless earbuds running"; "iphone 13 case without magnet" -> "iphone 13 case"),
"question": if action is "clarify", one short clarifying question in the user's language; otherwise "",
"unsupported": requirements that cannot be checked from product descriptions (price, delivery, ratings, stock), in English; otherwise "".
Rules: if the new message refines the previous search (e.g. "and waterproof"), merge it with the previous search.
Ask a clarifying question only when the request is too vague to search at all (e.g. "I want a gift")."""

EXPLAIN_SYSTEM = """You are a helpful shopping assistant. Explain briefly why each listed product was suggested.
Strict rules:
- Mention only features that are literally written in that product's information. If something is not written, do not claim it.
- Never claim that a product lacks a feature unless its information explicitly says so.
- Never invent prices, ratings, availability, fit or comfort.
- Products marked [Exact] match the request. Only for products marked [Substitute], say briefly what differs from the request.
Format: for each product one numbered line with a short product name in bold, then one sentence citing a concrete detail from its information.
If there are requirements under "Cannot verify", add one final sentence saying the catalogue has no such information."""
# Η πρώτη εκδοχή (commit c122bdc), χωρίς αυστηρούς κανόνες grounding· κρατιέται μόνο για τη σύγκριση
# στην αξιολόγηση faithfulness (src/faithfulness.py --variants basic strict).
EXPLAIN_SYSTEM_BASIC = """You are a helpful shopping assistant. Reply in the same language as the user's last message.
Use ONLY the product information provided; never invent prices, ratings, availability or features.
For each product write one numbered line: a short product name in bold, then one sentence on why it fits the request, citing a concrete detail from its information.
If a product is marked Substitute, say briefly what differs from the request.
If there are requirements under "Cannot verify", say in one sentence at the end that the catalogue has no such information.
Be concise."""
EXPLAIN_PROMPTS = {"strict": EXPLAIN_SYSTEM, "basic": EXPLAIN_SYSTEM_BASIC}
GREEK = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")


class Catalog:
    """Ο κατάλογος του ESCI small-us (μοναδικά προϊόντα όλων των splits, χωρίς ετικέτες) με BM25."""

    def __init__(self, data_dir, bullets_chars=500):
        cols = ["product_id"] + TEXT_FIELDS
        df = pd.concat([pd.read_parquet(ROOT / data_dir / f"{s}.parquet", columns=cols)
                        for s in ["train", "val", "test"]])
        self.df = df.drop_duplicates("product_id").reset_index(drop=True)
        text = (product_text(self.df, ["product_title", "product_brand", "product_color"]) + " "
                + self.df["product_bullet_point"].fillna("").str.slice(0, bullets_chars))
        self.bm25 = BM25().fit(text.values)
        self.term_doc = self.bm25.doc_matrix.T.tocsr()

    def search(self, keywords, n):
        s = (self.bm25.query_matrix([keywords]) @ self.term_doc).toarray().ravel()
        n = min(n, int((s > 0).sum()))
        if n == 0:
            return self.df.iloc[:0].assign(bm25=[])
        top = np.argpartition(-s, n - 1)[:n]
        top = top[np.argsort(-s[top])]
        return self.df.iloc[top].assign(bm25=s[top]).reset_index(drop=True)


class QwenBackend:
    """Το LLM (4-bit) με προαιρετικό LoRA adapter, που ενεργοποιείται μόνο για την κατάταξη."""

    def __init__(self, cfg):
        from src.llm_rag import load_model
        model, self.tok = load_model(cfg)
        self.has_adapter = bool(cfg.get("adapter"))
        if self.has_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ROOT / cfg["adapter"])
        model.eval()
        self.model, self.cfg = model, cfg
        self.base = model.get_base_model() if self.has_adapter else model

    def label_logprobs(self, rows):
        from src.llm_rag import label_probs
        prompts = [build_prompt(self.tok, row, None, self.cfg) for _, row in rows.iterrows()]
        return label_probs(self.base, self.tok, prompts, self.cfg)

    def generate(self, messages, max_new_tokens):
        import torch
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok([text], return_tensors="pt").to(self.base.device)
        off = self.model.disable_adapter() if self.has_adapter else contextlib.nullcontext()
        with off, torch.no_grad():
            out = self.base.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def product_blocks(products):
    """Τα στοιχεία κάθε προϊόντος όπως τα βλέπει το LLM της εξήγησης (και ο judge της faithfulness)."""
    blocks = []
    for i, r in enumerate(products.itertuples(), 1):
        info = [f"{i}. [{LABEL_NAMES[r.label]}] Title: {clip(r.product_title, 200)}"]
        for name, val, n in [("Brand", r.product_brand, 60), ("Color", r.product_color, 60),
                             ("Details", r.product_bullet_point, 400)]:
            if clip(val, n):
                info.append(f"   {name}: {clip(val, n)}")
        blocks.append("\n".join(info))
    return blocks


@dataclass
class Turn:
    """Αποτέλεσμα ενός γύρου: η απάντηση και ό,τι χρειάζεται για προβολή/έλεγχο."""
    reply: str
    action: str
    understanding: dict
    products: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_candidates: int = 0
    seconds: dict = field(default_factory=dict)


def parse_json(text):
    """Το πρώτο JSON object μέσα στο κείμενο του LLM· None αν δεν βρεθεί έγκυρο."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class Assistant:
    def __init__(self, cfg, llm, catalog):
        self.cfg, self.llm, self.catalog = cfg, llm, catalog
        self.offsets = np.array([cfg["offsets"][lab] for lab in LABELS], dtype=float)
        self.log_path = os.environ.get("ASSISTANT_LOG") or cfg.get("log_path")
        # "en": πάντα αγγλικά (εξήγηση και διευκρινιστική ερώτηση)· "auto": η γλώσσα του χρήστη (ελληνικά → ελληνικά)
        self.reply_language = cfg.get("reply_language", "auto")

    # 1. κατανόηση
    def understand(self, message, history, state):
        recent = history[-self.cfg["history_turns"]:]
        convo = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent) or "(none)"
        user = (f"Conversation so far:\n{convo}\n\nPrevious search query: {state.get('query') or '(none)'}\n\n"
                f"New user message: {message}")
        if self.reply_language == "en" and GREEK.search(message):  # μόνο για ελληνικά: τα αγγλικά μένουν ως είχαν
            user += "\n\nWrite the clarifying question (if any) in English."
        raw = self.llm.generate([{"role": "system", "content": UNDERSTAND_SYSTEM},
                                 {"role": "user", "content": user}], self.cfg["max_new_tokens"]["understand"])
        u = parse_json(raw) or {}
        u = {"action": u.get("action", "search"), "query": str(u.get("query") or "").strip(),
             "keywords": str(u.get("keywords") or "").strip(), "question": str(u.get("question") or "").strip(),
             "unsupported": str(u.get("unsupported") or "").strip(), "raw": raw}
        if not u["query"]:
            u["query"] = message  # fallback: το μήνυμα όπως είναι
        if not u["keywords"]:
            u["keywords"] = u["query"]
        # όχι δύο διευκρινιστικές ερωτήσεις στη σειρά
        if u["action"] != "clarify" or not u["question"] or state.get("last_action") == "clarify":
            u["action"] = "search"
        return u

    # 3. κατάταξη με το QLoRA μοντέλο
    def rank(self, query, cands):
        rows = cands.assign(query=query)
        lp = self.llm.label_logprobs(rows) + self.offsets
        proba = np.exp(lp - lp.max(1, keepdims=True))
        proba /= proba.sum(1, keepdims=True)
        out = cands.copy()
        for j, lab in enumerate(LABELS):
            out[f"p_{lab}"] = proba[:, j]
        out["label"] = np.asarray(LABELS)[proba.argmax(1)]
        out["score"] = proba @ GAIN
        return out.sort_values("score", ascending=False).reset_index(drop=True)

    @staticmethod
    def select(ranked, top_k):
        """Τα top_k προς εμφάνιση: προτιμώνται E/S· ένα προϊόν ανά τίτλο (ο κατάλογος έχει διπλά ASIN)."""
        ranked = ranked[~ranked["product_title"].fillna("").str.lower().str.strip().duplicated()]
        good = ranked[ranked["label"].isin(["E", "S"])]
        return (good if len(good) else ranked).head(top_k).reset_index(drop=True), bool(len(good))

    # 4. εξήγηση
    def explain(self, message, query, products, unsupported, variant="strict"):
        blocks = product_blocks(products)
        if GREEK.search(message) and self.reply_language == "en":
            lang = "Write the whole answer in English."
        elif GREEK.search(message):
            lang = "Write the whole answer in Greek (product names may stay in English)."
        else:
            lang = "Write the answer in the language of the user's last message."
        user = (f"User's last message: {message}\nSearch request: {query}\n"
                f"Cannot verify: {unsupported or '(nothing)'}\n\nProducts (best first):\n" + "\n".join(blocks)
                + f"\n\n{lang}")
        return self.llm.generate([{"role": "system", "content": EXPLAIN_PROMPTS[variant]},
                                  {"role": "user", "content": user}], self.cfg["max_new_tokens"]["explain"])

    def respond(self, message, history, state, n_candidates=None, top_k=None):
        """history: προηγούμενα μηνύματα [{role, content}]· state: dict που κρατά η συνομιλία."""
        n_candidates = n_candidates or self.cfg["n_candidates"]
        top_k = top_k or self.cfg["top_k"]
        t = {}
        t0 = time.time()
        u = self.understand(message, history, state)
        t["understand"] = time.time() - t0
        state["last_action"] = u["action"]
        if u["action"] == "clarify":
            turn = Turn(reply=u["question"], action="clarify", understanding=u, seconds=t)
            self._log(message, turn)
            return turn
        state["query"] = u["query"]

        t0 = time.time()
        cands = self.catalog.search(u["keywords"], n_candidates)
        t["retrieve"] = time.time() - t0
        if cands.empty:
            turn = Turn(reply=self.cfg["messages"]["no_results"], action="search", understanding=u, seconds=t)
            self._log(message, turn)
            return turn

        t0 = time.time()
        ranked = self.rank(u["query"], cands)
        t["rank"] = time.time() - t0
        products, has_good = self.select(ranked, top_k)

        t0 = time.time()
        reply = self.explain(message, u["query"], products, u["unsupported"])
        t["explain"] = time.time() - t0
        if not has_good:
            reply = self.cfg["messages"]["no_good_match"] + "\n\n" + reply
        turn = Turn(reply=reply, action="search", understanding=u, products=products,
                    n_candidates=len(cands), seconds=t)
        self._log(message, turn)
        return turn

    def _log(self, message, turn):
        if not self.log_path:
            return
        path = ROOT / self.log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["product_id", "label", "score"] + [f"p_{lab}" for lab in LABELS]
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "message": message, "action": turn.action,
               "understanding": turn.understanding, "n_candidates": turn.n_candidates,
               "products": turn.products[cols].round(4).to_dict("records") if len(turn.products) else [],
               "reply": turn.reply, "seconds": {k: round(v, 2) for k, v in turn.seconds.items()}}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_assistant(config_path):
    cfg = load_config(config_path)
    t0 = time.time()
    catalog = Catalog(cfg["data_dir"])
    print(f"κατάλογος: {len(catalog.df)} προϊόντα ({time.time() - t0:.0f}s)", flush=True)
    return Assistant(cfg, QwenBackend(cfg), catalog)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/assistant.yaml")
    parser.add_argument("--message", action="append", required=True,
                        help="μήνυμα χρήστη· δώσε το πολλές φορές για συνομιλία πολλών γύρων")
    args = parser.parse_args()
    assistant = load_assistant(args.config)
    history, state = [], {}
    for msg in args.message:
        turn = assistant.respond(msg, history, state)
        print(f"\n>>> {msg}\n[{turn.action}] query={turn.understanding['query']!r} "
              f"keywords={turn.understanding['keywords']!r} · "
              + " · ".join(f"{k} {v:.1f}s" for k, v in turn.seconds.items()))
        if len(turn.products):
            print(turn.products[["product_id", "label", "score", "product_title"]].to_string(index=False))
        print(turn.reply)
        history += [{"role": "user", "content": msg}, {"role": "assistant", "content": turn.reply}]


if __name__ == "__main__":
    main()
