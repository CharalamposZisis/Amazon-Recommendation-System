"""QLoRA fine-tuning του LLM (Qwen 2.5 7B, 4-bit) για ταξινόμηση E/S/C/I.

Ίδιο μοντέλο, ίδιο prompt και ίδιος τρόπος ανάγνωσης της απάντησης με το zero-shot του
src/llm_rag.py (k_examples = 0)· η μόνη διαφορά είναι ότι το LLM εκπαιδεύεται σε λυμένα ζεύγη του train.

- QLoRA: τα βάρη του μοντέλου μένουν παγωμένα σε 4-bit· εκπαιδεύονται μόνο μικροί πίνακες LoRA
  (rank r) δίπλα στα linear layers (~0,5% των παραμέτρων). Χωράει σε T4 (16GB).
- Loss: cross-entropy μόνο στα 4 logits των tokens E/S/C/I στη θέση της απάντησης, δηλαδή
  ακριβώς στο σημείο που διαβάζει και η αξιολόγηση.
- Δεδομένα: τυχαίο δείγμα `train_pairs` ζευγών ΜΟΝΟ από το train. Με `class_sampling_power` p
  η πιθανότητα επιλογής ενός ζεύγους είναι ∝ 1 / freq(κλάση)^p (0 = φυσική κατανομή, 1 = ισορροπημένη),
  ώστε το σπάνιο C να εμφανίζεται αρκετές φορές.
- Χωρίς επιλογή υπερπαραμέτρων στο val (κόστος GPU)· το val_q150 χρησιμοποιείται μόνο για calibration,
  όπως στο zero-shot.
- Έξοδος: results/<name>{,_calibrated}/ (metrics, predictions) και results/<name>/adapter/ (LoRA βάρη,
  εκτός git). Με --adapter φορτώνεται έτοιμος adapter και η εκπαίδευση παραλείπεται.

Χρήση (GPU· Colab):
    python -m src.qlora --config configs/llm_qlora_qwen7b.yaml [--max-queries 3 --train-pairs 32]
    python -m src.qlora --config configs/llm_qlora_qwen7b.yaml --adapter results/llm_qlora_qwen7b/adapter
    python -m src.qlora --config configs/llm_qlora_qwen7b.yaml --train-only   # μόνο adapter (για τον βοηθό)
    python -m src.qlora --config configs/llm_qlora_qwen7b.yaml --train-pairs 500   # καμπύλη μάθησης → _n500
    python -m src.qlora --config configs/llm_qlora_rag_qwen7b.yaml                 # QLoRA + RAG (k_examples 4)
"""
import argparse
import json
import time

import numpy as np

from src.baselines import ROOT, load_config, load_splits
from src.evaluate import LABELS
from src.llm_rag import (ExampleRetriever, build_prompt, load_eval_sets, load_model, score_eval_sets,
                         write_results)

LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


def sample_train(train, n, power, seed):
    """n ζεύγη από το train, με βάρος ∝ freq(κλάση)^(-power), χωρίς επανάληψη."""
    freq = train["esci_label"].map(train["esci_label"].value_counts(normalize=True)).to_numpy()
    w = freq ** (-power)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train), size=min(n, len(train)), replace=False, p=w / w.sum())
    return train.iloc[idx].reset_index(drop=True)


def label_token_ids(tok):
    ids = [tok.encode(lab, add_special_tokens=False) for lab in LABELS]
    assert all(len(i) == 1 for i in ids), ids
    return [i[0] for i in ids]


def train_lora(model, tok, train, cfg, out_dir, retriever=None):
    import torch
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             target_modules=lora["target_modules"], bias="none",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    base = model.get_base_model()  # Qwen2ForCausalLM με τα LoRA layers μέσα
    label_ids = torch.tensor(label_token_ids(tok), device=base.device)
    W = base.lm_head.weight[label_ids].detach()  # (4, hidden): μόνο οι γραμμές των E/S/C/I

    exs = retriever.examples_for(train, cfg["k_examples"], exclude_same_query=True) if retriever else {}
    prompts = [build_prompt(tok, row, exs.get(i), cfg) for i, row in train.iterrows()]
    y = torch.tensor(train["esci_label"].map(LABEL2ID).to_numpy())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    bs, accum = cfg["batch_size"], cfg["grad_accum"]
    order = np.random.default_rng(cfg["seed"]).permutation(len(prompts))
    n_steps = int(np.ceil(len(order) / (bs * accum)))
    warmup = max(1, int(cfg["warmup_ratio"] * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (n_steps - s) / max(1, n_steps - warmup))))
    scaler = torch.amp.GradScaler("cuda")
    print(f"train pairs {len(prompts)} · κατανομή {train['esci_label'].value_counts().to_dict()} · "
          f"optimizer steps {n_steps}")

    model.train()
    history, t0, running = [], time.time(), []
    for step in range(n_steps):
        chunk = order[step * bs * accum:(step + 1) * bs * accum]
        n_chunk = len(chunk)
        for start in range(0, n_chunk, bs):
            idx = chunk[start:start + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(base.device)
            with torch.autocast("cuda", dtype=torch.float16):
                last = base.model(**enc).last_hidden_state[:, -1]  # left padding → τελευταία θέση = απάντηση
            logits = last.float() @ W.float().T
            loss = torch.nn.functional.cross_entropy(logits, y[idx].to(base.device)) * len(idx) / n_chunk
            scaler.scale(loss).backward()
            running.append(loss.item() * n_chunk / len(idx))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 10 == 0 or step == n_steps - 1:
            el = time.time() - t0
            history.append({"step": step, "loss": round(float(np.mean(running)), 4), "seconds": round(el)})
            running = []
            print(f"  step {step + 1}/{n_steps} · loss {history[-1]['loss']} · "
                  f"ETA {el / (step + 1) * (n_steps - step - 1) / 60:.0f} λεπτά", flush=True)

    model.save_pretrained(out_dir / "adapter")
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.eval()
    base.config.use_cache = True
    return model, round(time.time() - t0)


def run(cfg, max_queries=None, train_pairs=None, adapter=None, train_only=False):
    import torch

    torch.manual_seed(cfg["seed"])
    name = cfg["name"]
    if train_pairs and train_pairs != cfg["train_pairs"] and not max_queries:
        name += f"_n{train_pairs}"  # καμπύλη μάθησης: π.χ. llm_qlora_qwen7b_n500
    name += "_smoke" if max_queries else ""
    out_dir = ROOT / "results" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(cfg["data_dir"], ["train", "val", "test"])
    eval_sets, tags = load_eval_sets(cfg, splits, max_queries)
    model, tok = load_model(cfg)
    # QLoRA + RAG (k_examples > 0): ίδια retrieved παραδείγματα στην εκπαίδευση και στην αξιολόγηση
    retriever = ExampleRetriever(splits["train"], cfg["example_pool_queries"]) if cfg["k_examples"] else None

    extra = {}
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ROOT / adapter)
        extra["adapter"] = str(adapter)
    else:
        cfg["train_pairs"] = train_pairs or cfg["train_pairs"]
        train = sample_train(splits["train"], cfg["train_pairs"], cfg["class_sampling_power"], cfg["seed"])
        model, seconds = train_lora(model, tok, train, cfg, out_dir, retriever)
        if train_only:
            print(f"adapter → {out_dir / 'adapter'} (χωρίς αξιολόγηση)")
            return
        extra = {"train_pairs": len(train), "train_label_counts": {k: int(v) for k, v in train["esci_label"].value_counts().items()},
                 "train_seconds": seconds}
    model.eval()
    with torch.no_grad():
        eval_cfg = {**cfg, "batch_size": cfg["batch_size_eval"]}
        logps = score_eval_sets(model.get_base_model(), tok, eval_sets, eval_cfg, out_dir, retriever)
    write_results({**cfg, "name": name}, name, eval_sets, tags, logps, extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-queries", type=int, default=None, help="smoke test σε λίγα queries")
    parser.add_argument("--train-pairs", type=int, default=None, help="αντικαθιστά το train_pairs του config")
    parser.add_argument("--adapter", default=None, help="έτοιμος LoRA adapter· χωρίς εκπαίδευση")
    parser.add_argument("--train-only", action="store_true", help="μόνο εκπαίδευση και αποθήκευση του adapter")
    args = parser.parse_args()
    run(load_config(args.config), args.max_queries, args.train_pairs, args.adapter, args.train_only)


if __name__ == "__main__":
    main()
