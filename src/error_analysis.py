"""Ποιοτική και ποσοτική ανάλυση λαθών (CPU, μόνο από predictions του results/).

Κύρια σύγκριση: το καλύτερο fine-tuned LLM (QLoRA) με τον fine-tuned cross-encoder, στο ίδιο υποσύνολο.
Έξοδος στο results/error_analysis/:
- summary.json                 κύριοι αριθμοί (συμφωνία μοντέλων, είδη λαθών)
- by_query_length.csv / .png   nDCG@10 ανά μήκος query (λέξεις)
- error_types.csv              ζεύγη gold→pred ανά μοντέλο και πόσα από τα λάθη του A κάνει και το B
- pair_agreement.csv           σωστό/λάθος ανά ζεύγος: και τα δύο, μόνο το A, μόνο το B, κανένα
- query_diff.csv               τα queries με τη μεγαλύτερη διαφορά nDCG@10 (A − B), προς τις δύο μεριές
- errors_sample.csv            στρωματοποιημένο δείγμα λαθών του A για χειροκίνητη κατηγοριοποίηση
                               (στήλη error_category· προτεινόμενες κατηγορίες στο CATEGORIES)

Χρήση:
    python -m src.error_analysis [--a llm_qlora_qwen7b_calibrated --b cross_encoder_minilm --subset q500]
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.baselines import ROOT, TEXT_FIELDS  # noqa: E402
from src.eda import INK, style  # noqa: E402
from src.evaluate import LABELS, attach_labels, per_query_ranking, rank_within_query  # noqa: E402
from src.figures import FAMILY, MODELS  # noqa: E402
from src.report import predictions_path  # noqa: E402
from src.subsets import load_subset  # noqa: E402

OUT = ROOT / "results" / "error_analysis"
# Προτεινόμενες κατηγορίες για τη χειροκίνητη ανάλυση (μία ανά γραμμή του errors_sample.csv)
CATEGORIES = {
    "annotation": "η gold ετικέτα φαίνεται αμφίβολη / ασυνεπής",
    "spec_mismatch": "λάθος μέγεθος, χρώμα, ποσότητα, μοντέλο ή συμβατότητα που ο ranker δεν πρόσεξε",
    "negation": "το query αποκλείει κάτι (without/no/not) που το προϊόν έχει",
    "brand": "λάθος ή άγνωστη μάρκα",
    "accessory": "αξεσουάρ/συμπλήρωμα αντί για το κύριο προϊόν (ή αντίστροφα)",
    "missing_info": "τα στοιχεία του προϊόντος δεν αρκούν για να κριθεί",
    "vague_query": "το query είναι πολύ γενικό για αυστηρή απόφαση E/S",
    "other": "άλλο",
}
MODELS_ALL = ["bm25_text", "dense_bge", "cross_encoder_minilm", "llm_rag_qwen7b_calibrated",
              "llm_zeroshot_qwen7b_calibrated", "llm_qlora_qwen7b_calibrated"]


def load(exp, gold, qids):
    p = pd.read_parquet(predictions_path(ROOT / "results" / exp, "test", None))
    p = p[p["query_id"].isin(qids)]
    return rank_within_query(attach_labels(p, gold), seed=42)


def length_bucket(n):
    return "1–2" if n <= 2 else "3–4" if n <= 4 else "5–7" if n <= 7 else "8+"


def run(a, b, subset_tag):
    OUT.mkdir(parents=True, exist_ok=True)
    sub = load_subset(f"configs/subsets/test_{subset_tag}.json")
    qids = set(sub["query_ids"])
    cols = ["query_id", "query", "product_id", "esci_label", "source"] + TEXT_FIELDS
    test = pd.read_parquet(ROOT / "data/processed/esci_small_us/test.parquet", columns=cols)
    test = test[test["query_id"].isin(qids)]
    gold = test[["query_id", "product_id", "esci_label", "source"]]
    qtext = test.drop_duplicates("query_id").set_index("query_id")["query"]
    words = qtext.str.split().str.len()

    ranked = {e: load(e, gold, qids) for e in MODELS_ALL if predictions_path(ROOT / "results" / e, "test").exists()}
    pq = {e: per_query_ranking(df)["ndcg@10"] for e, df in ranked.items()}

    # 1. μήκος query
    buckets = words.map(length_bucket)
    rows = []
    for e, s in pq.items():
        for bk, ids in buckets.groupby(buckets).groups.items():
            rows.append({"experiment": e, "query_words": bk, "n_queries": int(s.loc[ids].notna().sum()),
                         "ndcg@10": round(float(s.loc[ids].mean()), 4)})
    by_len = pd.DataFrame(rows)
    by_len.to_csv(OUT / "by_query_length.csv", index=False)
    fig_by_length(by_len)

    # 2. είδη λαθών και συμφωνία (ζεύγη)
    A = ranked[a].set_index(["query_id", "product_id"])
    B = ranked[b].set_index(["query_id", "product_id"]).loc[A.index]
    ok_a, ok_b = A["pred_label"] == A["esci_label"], B["pred_label"] == B["esci_label"]
    agree = pd.Series({"both_correct": (ok_a & ok_b).mean(), f"only_{a}": (ok_a & ~ok_b).mean(),
                       f"only_{b}": (~ok_a & ok_b).mean(), "both_wrong": (~ok_a & ~ok_b).mean()}).round(4)
    agree.rename("share_of_pairs").to_csv(OUT / "pair_agreement.csv")
    same_wrong = (~ok_a & ~ok_b & (A["pred_label"] == B["pred_label"]))
    et = []
    for g in LABELS:
        for p in LABELS:
            if g == p:
                continue
            m_a = (A["esci_label"] == g) & (A["pred_label"] == p)
            et.append({"gold": g, "pred": p, f"n_{a}": int(m_a.sum()),
                       f"n_{b}": int(((B["esci_label"] == g) & (B["pred_label"] == p)).sum()),
                       f"share_of_{a}_errors_also_made_by_{b}": round(float(same_wrong[m_a].mean()), 4)
                       if m_a.any() else None})
    et = pd.DataFrame(et).sort_values(f"n_{a}", ascending=False)
    et.to_csv(OUT / "error_types.csv", index=False)

    # 3. queries με τη μεγαλύτερη διαφορά
    d = (pq[a] - pq[b]).dropna()
    info = pd.DataFrame({"query": qtext, "source": test.drop_duplicates("query_id").set_index("query_id")["source"],
                         "n_candidates": test.groupby("query_id").size()})
    qd = pd.concat([d.nlargest(15), d.nsmallest(15)]).rename("ndcg10_diff").to_frame()
    qd = qd.join(pq[a].rename(f"ndcg10_{a}")).join(pq[b].rename(f"ndcg10_{b}")).join(info).round(4)
    qd.to_csv(OUT / "query_diff.csv")

    # 4. δείγμα λαθών του A για χειροκίνητη ανάλυση: 10 από καθένα από τα 6 συχνότερα είδη
    err = ranked[a][ranked[a]["pred_label"] != ranked[a]["esci_label"]].merge(
        test[["query_id", "product_id", "query", "product_title", "product_brand", "product_color"]],
        on=["query_id", "product_id"])
    err = err.merge(ranked[b][["query_id", "product_id", "pred_label"]].rename(columns={"pred_label": f"pred_{b}"}),
                    on=["query_id", "product_id"])
    top_types = et.head(6)[["gold", "pred"]].itertuples(index=False)
    smp = pd.concat([err[(err["esci_label"] == g) & (err["pred_label"] == p)].sample(
        min(10, ((err["esci_label"] == g) & (err["pred_label"] == p)).sum()), random_state=42)
        for g, p in top_types])
    smp = smp.assign(error_category="", notes="")[
        ["query_id", "query", "source", "product_id", "product_title", "product_brand", "product_color",
         "esci_label", "pred_label", f"pred_{b}", "score", "error_category", "notes"]]
    smp.to_csv(OUT / "errors_sample.csv", index=False)

    summary = {"A": a, "B": b, "subset": f"test_{subset_tag}", "pairs": len(A),
               "pair_agreement": agree.to_dict(),
               "same_wrong_label_share_of_A_errors": round(float(same_wrong.sum() / (~ok_a).sum()), 4),
               "query_ndcg10_diff": {"wins_A": int((d > 0).sum()), "ties": int((d == 0).sum()),
                                     "wins_B": int((d < 0).sum())},
               "top_error_types_A": et.head(6).to_dict("records"),
               "categories_for_manual_analysis": CATEGORIES}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["pair_agreement", "same_wrong_label_share_of_A_errors",
                                              "query_ndcg10_diff"]}, indent=2))
    print(et.head(8).to_string(index=False))


def fig_by_length(by_len):
    order = ["1–2", "3–4", "5–7", "8+"]
    exps = [e for e in MODELS_ALL if e in set(by_len["experiment"])]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    w = 0.8 / len(exps)
    x = np.arange(len(order))
    for k, e in enumerate(exps):
        d = by_len[by_len["experiment"] == e].set_index("query_words").reindex(order)
        ax.bar(x + (k - (len(exps) - 1) / 2) * w, d["ndcg@10"], width=w * 0.92,
               color=FAMILY[MODELS[e][1]][1], alpha=1.0 if "qlora" in e else 0.5 + 0.08 * k, label=MODELS[e][0])
    n = by_len[by_len["experiment"] == exps[0]].set_index("query_words").reindex(order)["n_queries"]
    ax.set_xticks(x, [f"{o} λέξεις\n(n={int(c)})" for o, c in zip(order, n)])
    ax.set_ylim(0.4, 0.9)
    ax.set_ylabel("nDCG@10")
    ax.legend(ncol=3, fontsize=7, loc="upper left")
    ax.set_title("nDCG@10 ανά μήκος query", color=INK)
    fig.savefig(OUT / "by_query_length.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="llm_qlora_qwen7b_calibrated")
    parser.add_argument("--b", default="cross_encoder_minilm")
    parser.add_argument("--subset", default="q500")
    args = parser.parse_args()
    style()
    run(args.a, args.b, args.subset)


if __name__ == "__main__":
    main()
