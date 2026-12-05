"""Paired bootstrap για τη διαφορά δύο μοντέλων σε μετρική ranking ανά query.

Ξαναδειγματίζει (με επανάθεση) τα queries B φορές και μετρά πόσο σταθερή είναι η μέση διαφορά
A − B. Δίνει 95% διάστημα εμπιστοσύνης και αμφίπλευρο p-value. Οι μετρικές ανά query βγαίνουν
από το src/evaluate.py (ίδιο tie-break με seed).

Με --metric macro_f1: το macro-F1 δεν είναι μέσος όρος ανά query, οπότε για κάθε query κρατάμε τον
confusion matrix (4x4) κάθε μοντέλου· σε κάθε bootstrap δείγμα αθροίζονται οι πίνακες των επιλεγμένων
queries και υπολογίζεται το macro-F1 των δύο μοντέλων (ίδια queries → paired).

Χρήση:
    python -m src.significance --split test --subset configs/subsets/test_q500.json \
        --pairs llm_zeroshot_qwen7b:cross_encoder_minilm llm_zeroshot_qwen7b:llm_rag_qwen7b
Έξοδος: results/significance_<split>[_<tag>].csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import LABELS, attach_labels, load_split, per_query_ranking, rank_within_query
from src.subsets import load_subset

ROOT = Path(__file__).resolve().parents[1]


def per_query(exp, split, gold, qids, metric, seed, tag=None):
    from src.report import predictions_path
    preds = pd.read_parquet(predictions_path(ROOT / "results" / exp, split, tag))
    if qids is not None:
        preds = preds[preds["query_id"].isin(qids)]
    df = attach_labels(preds, gold)
    if metric == "macro_f1":
        return per_query_confusion(df)
    return per_query_ranking(rank_within_query(df, seed))[metric]


def per_query_confusion(df):
    """Πίνακας (n_queries, 4, 4) με τον confusion matrix κάθε query (γραμμές = gold)."""
    if "pred_label" not in df or df["pred_label"].isna().any():
        raise ValueError("Το macro_f1 χρειάζεται pred_label σε όλα τα ζεύγη")
    idx = {lab: i for i, lab in enumerate(LABELS)}
    q = pd.factorize(df["query_id"], sort=True)
    cm = np.zeros((len(q[1]), len(LABELS), len(LABELS)), dtype=np.int64)
    np.add.at(cm, (q[0], df["esci_label"].map(idx).to_numpy(), df["pred_label"].map(idx).to_numpy()), 1)
    return pd.Series(list(cm), index=q[1])


def macro_f1_from_cm(cm):
    """cm: (..., 4, 4) → macro-F1 (..., ) με zero_division=0, όπως το sklearn."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    pred, gold = cm.sum(-2), cm.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(pred + gold > 0, 2 * tp / (pred + gold), 0.0)
    return f1.mean(-1)


def paired_bootstrap_f1(a, b, n_boot=10000, seed=0):
    qids = a.index.intersection(b.index)
    A, B = np.stack(a[qids].to_numpy()), np.stack(b[qids].to_numpy())
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, len(qids), len(qids))
        means[i] = macro_f1_from_cm(A[s].sum(0)) - macro_f1_from_cm(B[s].sum(0))
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"delta": macro_f1_from_cm(A.sum(0)) - macro_f1_from_cm(B.sum(0)), "ci_low": lo, "ci_high": hi,
            "p_value": p, "n_queries": len(qids)}


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    d = (a - b).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"delta": d.mean(), "ci_low": lo, "ci_high": hi, "p_value": p, "n_queries": len(d),
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--subset", default=None)
    parser.add_argument("--pairs", nargs="+", required=True, help="A:B, π.χ. llm_zeroshot_qwen7b:llm_rag_qwen7b")
    parser.add_argument("--metric", default="ndcg@10")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--name", default=None, help="επίθημα αρχείου εξόδου (για να μη γραφτεί πάνω σε υπάρχοντα πίνακα)")
    parser.add_argument("--seed", type=int, default=0, help="seed του bootstrap")
    args = parser.parse_args()

    gold = load_split(args.split)
    qids, key, tag = None, args.split, None
    if args.subset:
        sub = load_subset(args.subset)
        assert sub["split"] == args.split, (sub["split"], args.split)
        qids = set(sub["query_ids"])
        gold = gold[gold["query_id"].isin(qids)]
        tag = Path(args.subset).stem.split("_")[-1]
        key += "_" + tag

    cache, rows = {}, []
    for pair in args.pairs:
        a, b = pair.split(":")
        for e in (a, b):
            if e not in cache:
                cache[e] = per_query(e, args.split, gold, qids, args.metric, seed=42, tag=tag)
        boot = paired_bootstrap_f1 if args.metric == "macro_f1" else paired_bootstrap
        res = boot(cache[a], cache[b], args.n_boot, args.seed)
        rows.append({"A": a, "B": b, "metric": args.metric, **res})
    df = pd.DataFrame(rows).round(4)
    suffix = "" if args.metric == "ndcg@10" else "_" + args.metric.replace("@", "")
    if args.name:
        suffix += "_" + args.name
    df.to_csv(ROOT / "results" / f"significance_{key}{suffix}.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
