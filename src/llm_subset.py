"""Αξιολόγηση ενός ήδη αξιολογημένου LLM σε άλλο υποσύνολο queries (π.χ. case study Electronics).

Ίδιο μοντέλο, ίδιο prompt, ίδιος τρόπος ανάγνωσης P(E,S,C,I) με τα src/llm_rag.py και src/qlora.py.
Τα calibration offsets ΔΕΝ ξαναϋπολογίζονται: παίρνονται από το results/<name>_calibrated/
(επιλογή στο val_q150), ώστε το μοντέλο να είναι ακριβώς αυτό του κύριου πειράματος.

Έξοδος:
- results/<name>{,_calibrated}/predictions_<split>_<tag>.parquet (μόνο τα queries του υποσυνόλου).
  Το src/report.py --subset και το src/significance.py --subset τα προτιμούν αυτόματα.
- results/<name>/timing_<split>_<tag>.json: χρόνος, ζεύγη/s, GPU (για τον πίνακα κόστους, src/cost.py).

Χρήση (GPU· Colab):
    python -m src.llm_subset --config configs/llm_zeroshot_qwen7b.yaml --subset configs/subsets/test_electronics.json
    python -m src.llm_subset --config configs/llm_qlora_qwen7b.yaml --subset configs/subsets/test_electronics.json \
        --adapter results/llm_qlora_qwen7b/adapter
Με --max-queries N γίνεται μόνο smoke test (χωρίς εγγραφή predictions).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.baselines import ROOT, load_config, load_splits
from src.classifiers import to_predictions
from src.evaluate import LABELS
from src.llm_rag import ExampleRetriever, build_prompt, label_probs, load_model
from src.subsets import load_subset


def load_offsets(cfg):
    tag = Path(cfg["val_subset"]).stem.split("_")[-1]
    path = ROOT / "results" / f"{cfg['name']}_calibrated" / f"metrics_val_{tag}.json"
    off = json.loads(path.read_text(encoding="utf-8"))["offsets"]
    return np.array([off[lab] for lab in LABELS], dtype=float)


def softmax(lp):
    p = np.exp(lp - lp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def run(cfg, subset_path, adapter=None, max_queries=None):
    import torch

    torch.manual_seed(cfg["seed"])
    sub = load_subset(subset_path)
    split, tag = sub["split"], Path(subset_path).stem.split("_")[-1]
    offsets = load_offsets(cfg)
    needed = [split] + (["train"] if cfg.get("k_examples") else [])
    splits = load_splits(cfg["data_dir"], needed)
    qids = sub["query_ids"][:max_queries] if max_queries else sub["query_ids"]
    df = splits[split][splits[split]["query_id"].isin(set(qids))].reset_index(drop=True)
    print(f"{cfg['name']} · {tag}: {len(df)} ζεύγη, {df['query_id'].nunique()} queries · "
          f"offsets {dict(zip(LABELS, offsets))}")

    model, tok = load_model(cfg)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ROOT / adapter).get_base_model()
    model.eval()
    eval_cfg = {**cfg, "batch_size": cfg.get("batch_size_eval", cfg.get("batch_size", 8))}

    t0 = time.time()
    retriever = ExampleRetriever(splits["train"], cfg["example_pool_queries"]) if cfg.get("k_examples") else None
    exs = retriever.examples_for(df, cfg["k_examples"]) if retriever else {}
    prompts = [build_prompt(tok, row, exs.get(i), cfg) for i, row in df.iterrows()]
    t_prompts = time.time() - t0
    t0 = time.time()
    logp = label_probs(model, tok, prompts, eval_cfg)
    seconds = time.time() - t0

    n_tok = [len(tok(p).input_ids) for p in prompts[:300]]
    timing = {"experiment": cfg["name"], "subset": subset_path, "pairs": len(df),
              "queries": int(df["query_id"].nunique()), "seconds": round(seconds, 1),
              "prompt_build_seconds": round(t_prompts, 1), "pairs_per_second": round(len(df) / seconds, 2),
              "mean_prompt_tokens": round(float(np.mean(n_tok))), "batch_size": eval_cfg["batch_size"],
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "adapter": str(adapter) if adapter else None}
    print(json.dumps(timing, ensure_ascii=False))
    if max_queries:
        print("smoke test: δεν γράφονται predictions")
        return
    for variant, b in [("", np.zeros(len(LABELS))), ("_calibrated", offsets)]:
        vdir = ROOT / "results" / (cfg["name"] + variant)
        vdir.mkdir(parents=True, exist_ok=True)
        to_predictions(df, softmax(logp + b), LABELS).to_parquet(
            vdir / f"predictions_{split}_{tag}.parquet", index=False)
    (ROOT / "results" / cfg["name"] / f"timing_{split}_{tag}.json").write_text(
        json.dumps(timing, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--subset", required=True, help="π.χ. configs/subsets/test_electronics.json")
    parser.add_argument("--adapter", default=None, help="LoRA adapter (για το QLoRA μοντέλο)")
    parser.add_argument("--max-queries", type=int, default=None, help="smoke test")
    args = parser.parse_args()
    run(load_config(args.config), args.subset, args.adapter, args.max_queries)


if __name__ == "__main__":
    main()
