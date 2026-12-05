"""Σύγκριση με δημοσιευμένα αποτελέσματα στο ESCI (ενότητα 6.7 της εργασίας).

Το Task 1 του KDD Cup 2022 / Reddy et al. (2022) μετρά nDCG σε ΟΛΗ τη λίστα κάθε query (όχι @10), με gains
E=1 / S=0.1 / C=0.01 / I=0 (ίδια με τα δικά μας). Εδώ υπολογίζεται και το «πλήρες» nDCG για τα δικά μας
μοντέλα με τον ίδιο κώδικα (src/evaluate.py, k = μεγαλύτερο από κάθε λίστα υποψηφίων).
Το Task 2 μετρά micro-F1, που σε ταξινόμηση μίας ετικέτας ισούται με την accuracy.

Οι αριθμοί της βιβλιογραφίας είναι αντιγραμμένοι από τις πηγές (στήλη source) και ΔΕΝ είναι πλήρως
συγκρίσιμοι: άλλο υποσύνολο test (public test, πολυγλωσσικό, δείγματα 1k), άλλη έκδοση (small/large).
Η στήλη comparable_note το δηλώνει ανά γραμμή.

Χρήση:
    python -m src.published
Έξοδος: results/published_comparison.csv
"""
import json

import pandas as pd

from src.baselines import ROOT
from src.evaluate import attach_labels, load_split, per_query_ranking, rank_within_query
from src.report import predictions_path
from src.subsets import load_subset

FULL = 10_000  # μεγαλύτερο από κάθε λίστα υποψηφίων → nDCG σε όλη τη λίστα

OURS = [  # (experiment, σύνολο)· ο cross-encoder και στο q500 για σύγκριση με τα LLMs στο ίδιο σύνολο
    ("bm25_text", "test"), ("dense_bge", "test"), ("cross_encoder_minilm", "test"),
    ("cross_encoder_minilm", "test_q500"), ("llm_zeroshot_qwen7b_calibrated", "test_q500"),
    ("llm_rag_qwen7b_calibrated", "test_q500"), ("llm_qlora_qwen7b_calibrated", "test_q500"),
]

LITERATURE = [
    # Task 1 (ranking, nDCG σε όλη τη λίστα), Reddy et al. 2022, Table 4, public test, small version
    dict(work="Reddy et al. 2022 (ESCI paper)", model="BM25 (Terrier)", task="T1 ranking", metric="nDCG (full list)",
         value=0.675, setting="small version, public test, English (US)",
         source="https://arxiv.org/abs/2206.06588 (Table 4)",
         comparable_note="ίδιο task/locale/gains· άλλο υποσύνολο test· Terrier με προεπιλογές σε ένα κοινό ευρετήριο και για τα 3 locales (το δικό μας BM25 είναι μόνο US, σε τίτλο+brand+χρώμα+bullets+περιγραφή), γι' αυτό η μεγάλη διαφορά"),
    dict(work="Reddy et al. 2022 (ESCI paper)", model="Cross-encoder ms-marco-MiniLM-L-12-v2, fine-tuned", task="T1 ranking",
         metric="nDCG (full list)", value=0.857, setting="small version, public test, English (US)",
         source="https://arxiv.org/abs/2206.06588 (Table 4· το κελί metric είναι κενό, nDCG κατά το task)",
         comparable_note="ίδιο αρχικό μοντέλο με το δικό μας cross-encoder· άλλο υποσύνολο test και άλλη ρύθμιση εκπαίδευσης"),
    dict(work="Zhang et al. 2022 (νικητές KDD Cup Task 1)", model="Ensemble DeBERTa-v3 / InfoXLM / XLM-R", task="T1 ranking",
         metric="nDCG (full list)", value=0.9043, setting="πολυγλωσσικό (US/ES/JP), private leaderboard",
         source="https://arxiv.org/abs/2208.02958",
         comparable_note="πολυγλωσσικό, ensemble πολλών μεγάλων μοντέλων· όριο του τι πετυχαίνει ο διαγωνισμός"),
    dict(work="Zhang et al. 2022 (νικητές KDD Cup Task 1)", model="DeBERTa-v3-large (single model)", task="T1 ranking",
         metric="nDCG (full list)", value=0.9015, setting="πολυγλωσσικό, private leaderboard (εκπαίδευση μόνο σε αγγλικά)",
         source="https://arxiv.org/abs/2208.02958", comparable_note="όπως παραπάνω"),
    # Task 2 (ταξινόμηση E/S/C/I)
    dict(work="Reddy et al. 2022 (ESCI paper)", model="Frozen BERT + MLP", task="T2 E/S/C/I", metric="micro-F1",
         value=0.685, setting="large version, public test, English (US)",
         source="https://arxiv.org/abs/2206.06588 (Table 4)",
         comparable_note="large version (περισσότερα «εύκολα» queries, περισσότερα E)· micro-F1 = accuracy"),
    dict(work="Reddy et al. 2022 (ESCI repo)", model="baseline Task 2", task="T2 E/S/C/I", metric="macro-F1",
         value=0.23, setting="public test (χωρίς ανάλυση ανά locale)",
         source="https://github.com/amazon-science/esci-data (README, Results)",
         comparable_note="πολυγλωσσικό· δείχνει πόσο δύσκολο είναι το macro-F1 λόγω C"),
    dict(work="Palen-Michel et al. 2024", model="Llama-2-7B LoRA SFT (50k)", task="T2 E/S/C/I", metric="micro-F1",
         value=0.628, setting="δείγμα 1.000 ζευγών του test, locale/έκδοση δεν δηλώνονται",
         source="https://arxiv.org/abs/2408.12779 (Table 2)", comparable_note="μικρό δείγμα test· θορυβώδες"),
    dict(work="Palen-Michel et al. 2024", model="Llama-2-7B LoRA SFT (50k)", task="T2 E/S/C/I", metric="macro-F1",
         value=0.294, setting="όπως παραπάνω", source="https://arxiv.org/abs/2408.12779 (Table 2)",
         comparable_note="όπως παραπάνω"),
    dict(work="Palen-Michel et al. 2024", model="BERT-base fine-tuned (50k)", task="T2 E/S/C/I", metric="macro-F1",
         value=0.368, setting="όπως παραπάνω", source="https://arxiv.org/abs/2408.12779 (Table 2)",
         comparable_note="όπως παραπάνω"),
    dict(work="Palen-Michel et al. 2024", model="Mixtral 8x22B zero-shot", task="T2 E/S/C/I", metric="macro-F1",
         value=0.199, setting="όπως παραπάνω", source="https://arxiv.org/abs/2408.12779 (Table 2)",
         comparable_note="όπως παραπάνω· in-context χωρίς εκπαίδευση"),
]


def ours():
    rows = []
    for exp, where in OURS:
        gold = load_split("test")
        tag = None
        if where == "test_q500":
            gold = gold[gold["query_id"].isin(set(load_subset("configs/subsets/test_q500.json")["query_ids"]))]
        p = pd.read_parquet(predictions_path(ROOT / "results" / exp, "test", tag))
        p = p[p["query_id"].isin(set(gold["query_id"]))]
        pq = per_query_ranking(rank_within_query(attach_labels(p, gold), seed=0), ks=(10, FULL))
        m = json.loads((ROOT / "results" / exp / f"metrics_{where}.json").read_text())
        cls = m.get("classification", {})
        setting = "small version, όλο το test US (8.956 queries)" if where == "test" else "small version, test_q500 (500 queries US)"
        for metric, value in [("nDCG (full list)", pq[f"ndcg@{FULL}"].mean()), ("nDCG@10", pq["ndcg@10"].mean()),
                              ("micro-F1 (=accuracy)", cls.get("accuracy")), ("macro-F1", cls.get("macro_f1"))]:
            if value is not None:
                rows.append(dict(work="Η παρούσα εργασία", model=exp, task="T1 ranking" if "nDCG" in metric else "T2 E/S/C/I",
                                 metric=metric, value=round(float(value), 4), setting=setting,
                                 source="results/ (src/evaluate.py)", comparable_note=""))
    return rows


def main():
    df = pd.DataFrame(ours() + LITERATURE)
    out = ROOT / "results" / "published_comparison.csv"
    df.to_csv(out, index=False)
    print(df[["work", "model", "metric", "value", "setting"]].to_string(index=False))


if __name__ == "__main__":
    main()
