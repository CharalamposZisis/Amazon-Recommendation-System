"""Πίνακας κόστους: δεδομένα εκπαίδευσης, χρόνος εκπαίδευσης και πρόβλεψης ανά μοντέλο.

Μόνο μετρημένοι χρόνοι από αρχεία του results/ (καμία εκτίμηση):
- cross-encoder: history[].seconds (κάθε epoch, μαζί με την πρόβλεψη στο val) και predict_seconds (όλο το test).
- dense: seconds (κωδικοποίηση + scoring όλου του test).
- LLMs: results/<exp>/timing_<split>_<tag>.json (src/llm_rag.py, src/qlora.py, src/llm_subset.py).
- QLoRA: train_seconds.
- BM25 / TF-IDF: μετριούνται εδώ στη CPU (--measure-cpu): fit στον κατάλογο + scoring του test.
- Βοηθός: μέση καθυστέρηση ανά γύρο από results/faithfulness/generations.jsonl.
Τα ζεύγη/s δεν είναι απολύτως συγκρίσιμα μεταξύ διαφορετικού υλικού (CPU vs T4)· η στήλη hardware το δηλώνει.

Χρήση:
    python -m src.cost [--measure-cpu]
Έξοδος: results/cost.csv (και markdown στην οθόνη).
"""
import argparse
import json
import platform
import time

import pandas as pd

from src.baselines import ROOT

GPU_DEFAULT = "Tesla T4 (Colab)"  # τα Colab πειράματα πριν την καταγραφή GPU έτρεξαν σε T4


def read(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def n_train_pairs():
    return len(pd.read_parquet(ROOT / "data/processed/esci_small_us/train.parquet", columns=["query_id"]))


def measure_cpu():
    from src.baselines import BM25, TfIdf, build_catalogue, load_config, load_splits, pair_scores
    splits = load_splits("data/processed/esci_small_us", ["train", "val", "test"])
    rows = []
    for name, cls in [("bm25_text", BM25), ("tfidf_text", TfIdf)]:
        cfg = load_config(f"configs/{name}.yaml")
        t0 = time.time()
        cat = build_catalogue(splits, cfg["fields"])
        model = (cls(**cfg.get("bm25", {})) if cls is BM25 else cls()).fit(cat.values)
        fit = time.time() - t0
        t0 = time.time()
        pair_scores(model, cat.index, splits["test"])
        pred = time.time() - t0
        rows.append({"experiment": name, "train_seconds": round(fit, 1), "infer_pairs": len(splits["test"]),
                     "infer_seconds": round(pred, 1), "hardware": f"CPU ({platform.processor() or 'local'})",
                     "note": "fit = στατιστικά λέξεων στον κατάλογο (χωρίς ετικέτες)"})
    return rows


def collect(measure):
    res = ROOT / "results"
    rows = measure_cpu() if measure else []
    n_train = n_train_pairs()

    ce = read(res / "cross_encoder_minilm" / "metrics_test.json")
    if ce:
        rows.append({"experiment": "cross_encoder_minilm", "train_pairs": n_train,
                     "train_seconds": sum(h["seconds"] for h in ce["history"]),
                     "infer_pairs": ce["n_rows"], "infer_seconds": ce["predict_seconds"], "hardware": GPU_DEFAULT,
                     "note": f"{len(ce['history'])} epochs· ο χρόνος εκπαίδευσης περιέχει και την πρόβλεψη στο val"})
    for e in ["dense_minilm", "dense_bge"]:
        d = read(res / e / "metrics_test.json")
        if d:
            rows.append({"experiment": e, "train_pairs": 0, "train_seconds": 0, "infer_pairs": d["n_rows"],
                         "infer_seconds": d["seconds"], "hardware": GPU_DEFAULT, "note": "χωρίς εκπαίδευση"})
    for d in sorted(res.glob("llm_*")):
        if d.name.endswith("_calibrated") or d.name.endswith("_smoke"):
            continue
        m = read(d / "metrics_test_q500.json") or {}
        timings = sorted(d.glob("timing_test_*.json"))
        base = {"experiment": d.name, "train_pairs": m.get("train_pairs", 0),
                "train_seconds": m.get("train_seconds", 0)}
        if not timings:
            rows.append({**base, "hardware": GPU_DEFAULT,
                         "note": "δεν καταγράφηκε χρόνος πρόβλεψης (τρέξιμο πριν την καταγραφή)"})
        for t in timings:
            tm = read(t)
            rows.append({**base, "infer_pairs": tm["pairs"], "infer_seconds": tm["seconds"],
                         "hardware": tm.get("gpu", GPU_DEFAULT),
                         "note": f"πρόβλεψη στο {t.stem.removeprefix('timing_')} · ~{tm['mean_prompt_tokens']} tokens/prompt"})
    df = pd.DataFrame(rows)
    df["pairs_per_second"] = (df["infer_pairs"] / df["infer_seconds"]).round(1)
    df["train_minutes"] = (df["train_seconds"] / 60).round(1)
    cols = ["experiment", "train_pairs", "train_minutes", "infer_pairs", "infer_seconds", "pairs_per_second",
            "hardware", "note"]
    return df.reindex(columns=cols)


def assistant_latency():
    p = ROOT / "results" / "faithfulness" / "generations.jsonl"
    if not p.exists():
        return None
    lat = pd.DataFrame([json.loads(line)["seconds"] for line in p.read_text(encoding="utf-8").splitlines()])
    return lat.mean().round(2).to_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure-cpu", action="store_true", help="μέτρηση BM25/TF-IDF τώρα στη CPU")
    args = parser.parse_args()
    df = collect(args.measure_cpu)
    out = ROOT / "results" / "cost.csv"
    if not args.measure_cpu and out.exists():  # κράτα τις μετρήσεις CPU από προηγούμενο τρέξιμο
        old = pd.read_csv(out)
        df = pd.concat([old[old["hardware"].astype(str).str.startswith("CPU")], df], ignore_index=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    lat = assistant_latency()
    if lat:
        (ROOT / "results" / "assistant_latency.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
        print("βοηθός, μέσος χρόνος ανά βήμα (s):", lat)


if __name__ == "__main__":
    main()
