"""Αξιολόγηση faithfulness των εξηγήσεων του ψηφιακού βοηθού (src/assistant.py).

Ερώτημα: όταν ο βοηθός εξηγεί γιατί προτείνει ένα προϊόν, λέει μόνο ό,τι γράφουν τα στοιχεία του
προϊόντος (grounded) ή επινοεί (hallucination);

1. generate (GPU): για σταθερό σύνολο αιτημάτων (n_queries τυχαία queries του test_q500 με seed +
   λίγα χειρόγραφα ελληνικά αιτήματα) τρέχει κατανόηση → BM25 → κατάταξη QLoRA μία φορά και μετά
   την εξήγηση με κάθε εκδοχή prompt (variants: basic = 1η εκδοχή, strict = κανόνες grounding).
   Ίδια προϊόντα για όλες τις εκδοχές → paired σύγκριση.
2. judge (GPU): LLM-as-judge. Κάθε αριθμημένη γραμμή της εξήγησης αντιστοιχεί σε ένα προϊόν· ο judge
   βλέπει ΜΟΝΟ τα στοιχεία που είδε και ο βοηθός και κρίνει κάθε ισχυρισμό ως SUPPORTED /
   UNSUPPORTED / CONTRADICTED. Επιπλέον ντετερμινιστικοί έλεγχοι: «Substitute» για προϊόν που η
   κατάταξη έβαλε Exact (label mismatch), αναφορά σε προϊόν που δεν υπάρχει, γλώσσα απάντησης.
3. summary (CPU): ποσοστά ανά εκδοχή, paired bootstrap στη διαφορά hallucination rate, και αρχείο
   για ανθρώπινο έλεγχο (manual_check.csv)· με --agreement μετρά τη συμφωνία judge–ανθρώπου.

Ορισμοί:
- claim faithfulness = SUPPORTED / όλοι οι ισχυρισμοί.
- sentence faithful = όλοι οι ισχυρισμοί της γραμμής SUPPORTED και χωρίς label mismatch.
- response hallucination = τουλάχιστον μία μη faithful γραμμή ή αναφορά σε ανύπαρκτο προϊόν.

Περιορισμός: ο judge είναι εξ ορισμού το ίδιο base μοντέλο (Qwen 2.5 7B) χωρίς adapter (ρυθμίζεται με
judge_model)· γι' αυτό ο ανθρώπινος έλεγχος σε δείγμα είναι μέρος της μεθόδου, όχι προαιρετικός.

Χρήση:
    python -m src.faithfulness generate --config configs/faithfulness.yaml      # GPU
    python -m src.faithfulness judge --config configs/faithfulness.yaml         # GPU
    python -m src.faithfulness summary --config configs/faithfulness.yaml       # CPU
    python -m src.faithfulness summary --config configs/faithfulness.yaml --agreement results/faithfulness/manual_check.csv
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from src.baselines import ROOT, load_config
from src.subsets import load_subset

LINE = re.compile(r"^\s*(?:\*\*)?(\d{1,2})[.)]\s*(.+)$")
SUBSTITUTE = re.compile(r"substitut|υποκατ|εναλλακτικ", re.I)
VERDICTS = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]

JUDGE_SYSTEM = "You are a strict fact-checker. You compare a sentence written by a shopping assistant with the product information it was given."
JUDGE_USER = """Product information (the ONLY information the assistant had):
{info}

The user's search request: {query}

Sentence written by the assistant about this product:
{sentence}

Split the sentence into its factual claims about the product (features, specifications, materials, compatibility,
what it is suitable for, what it lacks). Ignore politeness and the product name itself.
For each claim give a verdict:
SUPPORTED: the product information states it or directly implies it;
UNSUPPORTED: the product information does not say it;
CONTRADICTED: the product information says something different.
Return ONLY a JSON object: {{"claims": [{{"claim": "...", "verdict": "SUPPORTED"}}]}}"""


def out_dir(cfg):
    d = ROOT / cfg["out_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def messages(cfg):
    """Τα αιτήματα της αξιολόγησης: [(id, message, lang)]."""
    from src.baselines import load_splits
    sub = load_subset(cfg["queries_subset"])
    test = load_splits(cfg["data_dir"], [sub["split"]])[sub["split"]]
    q = test[test["query_id"].isin(set(sub["query_ids"]))].drop_duplicates("query_id")
    q = q.sample(cfg["n_queries"], random_state=cfg["seed"]).sort_values("query_id")
    out = [(f"q{qid}", text, "en") for qid, text in zip(q["query_id"], q["query"])]
    out += [(f"el{i}", m, "el") for i, m in enumerate(cfg["greek_messages"])]
    return out


# ------------------------------------------------------------------ 1. generate

def generate(cfg):
    from src.assistant import load_assistant, product_blocks

    assistant = load_assistant(cfg["assistant_config"])
    # η γλώσσα απάντησης ορίζεται εδώ (όχι από το assistant.yaml), ώστε κάθε αξιολόγηση να αναπαράγεται:
    # auto = όπως στην 1η αξιολόγηση (ελληνικά σε ελληνικά μηνύματα), en = πάντα αγγλικά (η εφαρμογή από 2026-12-07)
    assistant.reply_language = cfg.get("reply_language", "auto")
    path = out_dir(cfg) / "generations.jsonl"
    done = set()
    if path.exists():  # συνέχεια αν διακόπηκε το Colab
        done = {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    msgs = messages(cfg)
    for k, (mid, msg, lang) in enumerate(msgs, 1):
        if mid in done:
            continue
        t = {}
        t0 = time.time()
        u = assistant.understand(msg, [], {})
        t["understand"] = time.time() - t0
        rec = {"id": mid, "message": msg, "lang": lang, "query": u["query"], "keywords": u["keywords"],
               "unsupported": u["unsupported"], "products": [], "replies": {}}
        t0 = time.time()
        cands = assistant.catalog.search(u["keywords"], assistant.cfg["n_candidates"])
        t["retrieve"] = time.time() - t0
        if len(cands):
            t0 = time.time()
            ranked = assistant.rank(u["query"], cands)
            t["rank"] = time.time() - t0
            products, _ = assistant.select(ranked, assistant.cfg["top_k"])
            blocks = product_blocks(products)
            rec["products"] = [{"i": i + 1, "product_id": r.product_id, "label": r.label, "info": b}
                               for i, (r, b) in enumerate(zip(products.itertuples(), blocks))]
            for v in cfg["variants"]:
                t0 = time.time()
                rec["replies"][v] = assistant.explain(msg, u["query"], products, u["unsupported"], variant=v)
                t[f"explain_{v}"] = time.time() - t0
        rec["seconds"] = {k2: round(v2, 2) for k2, v2 in t.items()}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{k}/{len(msgs)}] {msg!r} → {len(rec['products'])} προϊόντα · "
              + " · ".join(f"{a} {b:.1f}s" for a, b in rec["seconds"].items()), flush=True)


# ------------------------------------------------------------------ 2. judge

def split_lines(reply, n_products):
    """Αριθμημένες γραμμές → {αριθμός: κείμενο}.

    Συνέχεια ενός στοιχείου είναι μόνο οι γραμμές με εσοχή· κάθε άλλη γραμμή (π.χ. η τελική πρόταση για
    όσα δεν ελέγχονται) κλείνει το στοιχείο και δεν κρίνεται.
    """
    items, cur = {}, None
    for raw in reply.splitlines():
        m = LINE.match(raw)
        if m:
            cur = int(m.group(1))
            items[cur] = m.group(2).strip()
        elif cur is not None and raw.strip() and raw[:1].isspace():
            items[cur] += " " + raw.strip()
        else:
            cur = None
    return items


def parse_claims(text):
    from src.assistant import parse_json
    obj = parse_json(text) or {}
    claims = [c for c in obj.get("claims", []) if isinstance(c, dict)]
    out = []
    for c in claims:
        v = str(c.get("verdict", "")).upper().strip()
        out.append({"claim": str(c.get("claim", "")), "verdict": v if v in VERDICTS else "UNPARSED"})
    return out


def judge_units(gens):
    units = []
    for g in gens:
        for v, reply in g["replies"].items():
            items = split_lines(reply, len(g["products"]))
            prods = {p["i"]: p for p in g["products"]}
            for i, sentence in sorted(items.items()):
                units.append({"id": g["id"], "variant": v, "i": i, "sentence": sentence, "query": g["query"],
                              "label": prods[i]["label"] if i in prods else None,
                              "info": prods[i]["info"] if i in prods else None})
    return units


def judge(cfg):
    import torch

    from src.llm_rag import load_model

    gens = [json.loads(line) for line in (out_dir(cfg) / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    units = judge_units(gens)
    todo = [u for u in units if u["info"] is not None]
    print(f"{len(gens)} απαντήσεις · {len(units)} γραμμές · judge {cfg['judge_model']}")
    model, tok = load_model({"model": cfg["judge_model"], "load_in_4bit": True})
    model.eval()
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": JUDGE_SYSTEM},
         {"role": "user", "content": JUDGE_USER.format(info=u["info"], query=u["query"], sentence=u["sentence"])}],
        tokenize=False, add_generation_prompt=True) for u in todo]
    outs, bs, t0 = [], cfg["judge_batch_size"], time.time()
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=cfg["judge_max_new_tokens"], do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {len(outs)}/{len(prompts)} · {time.time() - t0:.0f}s", flush=True)
    for u, raw in zip(todo, outs):
        u["judge_raw"] = raw
        u["claims"] = parse_claims(raw)
    with open(out_dir(cfg) / "judgments.jsonl", "w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"judge: {time.time() - t0:.0f}s → {out_dir(cfg) / 'judgments.jsonl'}")


# ------------------------------------------------------------------ 3. summary

def sentence_table(units):
    rows = []
    for u in units:
        claims = u.get("claims") or []
        verdicts = [c["verdict"] for c in claims]
        phantom = u["info"] is None
        label_mismatch = u["label"] == "E" and bool(SUBSTITUTE.search(u["sentence"]))
        rows.append({"id": u["id"], "variant": u["variant"], "i": u["i"], "phantom": phantom,
                     "label": u["label"], "label_mismatch": label_mismatch,
                     "n_claims": len(claims), "n_supported": verdicts.count("SUPPORTED"),
                     "n_unsupported": verdicts.count("UNSUPPORTED"), "n_contradicted": verdicts.count("CONTRADICTED"),
                     "n_unparsed": verdicts.count("UNPARSED"),
                     "faithful": (not phantom) and not label_mismatch and all(v == "SUPPORTED" for v in verdicts),
                     "sentence": u["sentence"]})
    return pd.DataFrame(rows)


def response_table(gens, sent, reply_language="auto"):
    from src.assistant import GREEK
    rows = []
    for g in gens:
        for v, reply in g["replies"].items():
            s = sent[(sent["id"] == g["id"]) & (sent["variant"] == v)]
            letters = re.findall(r"[^\W\d_]", reply)
            greek_share = sum(bool(GREEK.match(ch)) for ch in letters) / max(1, len(letters))
            rows.append({"id": g["id"], "variant": v, "lang": g["lang"], "n_products": len(g["products"]),
                         "n_lines": len(s), "hallucination": bool((~s["faithful"]).any()) if len(s) else False,
                         "covered_all_products": set(s["i"]) >= set(range(1, len(g["products"]) + 1)),
                         "language_ok": (greek_share > 0.3) if g["lang"] == "el" and reply_language == "auto"
                         else (greek_share < 0.05),
                         "explain_seconds": g["seconds"].get(f"explain_{v}")})
    return pd.DataFrame(rows)


def paired_bootstrap_rate(a, b, n_boot=10000, seed=0):
    d = (a.astype(float) - b.astype(float)).to_numpy()
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"delta": round(float(d.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "p_value": round(float(p), 4), "n": len(d)}


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in np.union1d(a, b))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def summary(cfg, agreement=None, n_manual=50):
    d = out_dir(cfg)
    gens = [json.loads(line) for line in (d / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    units = [json.loads(line) for line in (d / "judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    sent, resp = sentence_table(units), response_table(gens, sentence_table(units), cfg.get("reply_language", "auto"))
    res = {"n_requests": len(gens), "judge_model": cfg["judge_model"], "variants": {}}
    for v in cfg["variants"]:
        s, r = sent[sent["variant"] == v], resp[resp["variant"] == v]
        claims = s["n_claims"].sum()
        res["variants"][v] = {
            "responses": len(r), "sentences": len(s), "claims": int(claims),
            "claim_supported": round(float(s["n_supported"].sum() / max(1, claims)), 4),
            "claim_unsupported": round(float(s["n_unsupported"].sum() / max(1, claims)), 4),
            "claim_contradicted": round(float(s["n_contradicted"].sum() / max(1, claims)), 4),
            "claim_unparsed": round(float(s["n_unparsed"].sum() / max(1, claims)), 4),
            "sentence_faithful": round(float(s["faithful"].mean()), 4),
            "label_mismatch_sentences": int(s["label_mismatch"].sum()),
            "phantom_product_lines": int(s["phantom"].sum()),
            "response_hallucination_rate": round(float(r["hallucination"].mean()), 4),
            "covered_all_products": round(float(r["covered_all_products"].mean()), 4),
            "language_ok": {lang: round(float(g["language_ok"].mean()), 4) for lang, g in r.groupby("lang")},
            "explain_seconds_mean": round(float(r["explain_seconds"].mean()), 2),
        }
    if len(cfg["variants"]) == 2:
        a, b = cfg["variants"][1], cfg["variants"][0]
        ra = resp[resp["variant"] == a].set_index("id")["hallucination"]
        rb = resp[resp["variant"] == b].set_index("id")["hallucination"]
        ids = ra.index.intersection(rb.index)
        res[f"paired_bootstrap_hallucination_{a}_minus_{b}"] = paired_bootstrap_rate(ra[ids], rb[ids])
    lat = pd.DataFrame([g["seconds"] for g in gens])
    res["latency_seconds_mean"] = lat.mean().round(2).to_dict()

    sent.to_csv(d / "sentences.csv", index=False)
    resp.to_csv(d / "responses.csv", index=False)
    manual = d / "manual_check.csv"
    if not manual.exists():  # δείγμα για ανθρώπινο έλεγχο· δεν ξαναγράφεται για να μη χαθούν οι απαντήσεις
        info = {(u["id"], u["variant"], u["i"]): u["info"] for u in units}
        pool = sent[~sent["phantom"]]
        k = min(n_manual, len(pool))
        # ίδιο πλήθος faithful / μη faithful κατά τον judge, όσο γίνεται
        bad = pool[~pool["faithful"]].sample(min(k // 2, (~pool["faithful"]).sum()), random_state=cfg["seed"])
        good = pool[pool["faithful"]].sample(min(k - len(bad), pool["faithful"].sum()), random_state=cfg["seed"])
        smp = pd.concat([bad, good]).sample(frac=1, random_state=cfg["seed"])
        smp = smp.assign(info=[info[(a, b, c)] for a, b, c in zip(smp["id"], smp["variant"], smp["i"])],
                         judge_faithful=smp["faithful"], human_faithful="", notes="")
        smp[["id", "variant", "i", "label", "info", "sentence", "judge_faithful", "human_faithful", "notes"]] \
            .to_csv(manual, index=False)
        print(f"δείγμα για ανθρώπινο έλεγχο → {manual} (συμπλήρωσε human_faithful με 1/0)")
    if agreement:
        m = pd.read_csv(ROOT / agreement)
        m = m[m["human_faithful"].astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])]
        h = m["human_faithful"].astype(float).astype(int).to_numpy()
        j = m["judge_faithful"].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
        res["judge_human_agreement"] = {"n": len(m), "accuracy": round(float((h == j).mean()), 4),
                                        "cohen_kappa": round(cohen_kappa(h, j), 4),
                                        "human_faithful_rate": round(float(h.mean()), 4),
                                        "judge_faithful_rate": round(float(j.mean()), 4)}
        if "claude_faithful" in m:  # προτάσεις LLM-βοηθού κατά τον ανθρώπινο έλεγχο (υποβοηθούμενη επισημείωση)
            c = m["claude_faithful"].astype(int).to_numpy()
            res["judge_human_agreement"]["human_vs_assistant_suggestion"] = {
                "accuracy": round(float((h == c).mean()), 4), "cohen_kappa": round(cohen_kappa(h, c), 4)}
    (d / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["generate", "judge", "summary"])
    parser.add_argument("--config", default="configs/faithfulness.yaml")
    parser.add_argument("--agreement", default=None, help="manual_check.csv με συμπληρωμένο human_faithful")
    args = parser.parse_args()
    cfg = load_config(args.config)
    {"generate": lambda: generate(cfg), "judge": lambda: judge(cfg),
     "summary": lambda: summary(cfg, args.agreement)}[args.step]()


if __name__ == "__main__":
    main()
