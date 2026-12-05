"""Γραφήματα του κεφαλαίου αποτελεσμάτων (μόνο από αρχεία του results/· CPU).

Έξοδος στο results/figures/:
- main_<tag>.png            nDCG@10 και macro-F1 ανά μοντέλο (ένα panel ανά μετρική, ίδια σειρά)
- f1_per_class_<tag>.png    F1 ανά κλάση E/S/C/I για τα κύρια μοντέλα
- confusion_<tag>.png       row-normalised confusion matrices (κύρια μοντέλα)
- ndcg_by_source_<tag>.png  nDCG@10 ανά πηγή query (negations, parse_pattern, ...)
- significance_<tag>.png    διαφορές με 95% CI (paired bootstrap) για nDCG@10 και macro-F1
- qlora_loss.png            καμπύλη loss της εκπαίδευσης QLoRA
- learning_curve.png        nDCG@10 / macro-F1 vs train_pairs (αν έχουν τρέξει τα llm_qlora_qwen7b_n*)
- case_study.png            test_q500 vs Electronics (αν υπάρχουν metrics_test_electronics.json)

Χρήση:
    python -m src.figures [--subset q500]
"""
import argparse
import json
import re

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.baselines import ROOT  # noqa: E402
from src.eda import INK, LABEL_COLORS, MUTED, style  # noqa: E402
from src.evaluate import LABELS  # noqa: E402

OUT = ROOT / "results" / "figures"
# εμφανιζόμενο όνομα και οικογένεια· η σειρά είναι η σειρά παρουσίασης στην εργασία
MODELS = {
    "random": ("Random", "baseline"),
    "majority": ("Majority", "baseline"),
    "tfidf_text": ("TF-IDF", "baseline"),
    "bm25_text": ("BM25", "baseline"),
    "logreg_lexical_balanced": ("LogReg (lexical)", "baseline"),
    "dense_minilm": ("Dense MiniLM", "dense"),
    "dense_bge": ("Dense BGE", "dense"),
    "cross_encoder_minilm": ("Cross-encoder (fine-tuned)", "cross"),
    "llm_rag_qwen7b_calibrated": ("Qwen 7B + RAG", "llm"),
    "llm_zeroshot_qwen7b_calibrated": ("Qwen 7B zero-shot", "llm"),
    "llm_qlora_rag_qwen7b_calibrated": ("Qwen 7B QLoRA + RAG", "qlora"),
    "llm_qlora_qwen7b_calibrated": ("Qwen 7B QLoRA", "qlora"),
}
FAMILY = {"baseline": ("Lexical / baselines", "#9a9890"), "dense": ("Dense retrieval", LABEL_COLORS["C"]),
          "cross": ("Cross-encoder", LABEL_COLORS["I"]), "llm": ("LLM χωρίς εκπαίδευση", LABEL_COLORS["S"]),
          "qlora": ("LLM με QLoRA", LABEL_COLORS["E"])}
MAIN = ["bm25_text", "cross_encoder_minilm", "llm_rag_qwen7b_calibrated", "llm_zeroshot_qwen7b_calibrated",
        "llm_qlora_qwen7b_calibrated"]


SHORT = {"bm25_text": "BM25", "dense_bge": "BGE", "logreg_lexical_balanced": "LogReg",
         "cross_encoder_minilm": "Cross-enc.", "llm_rag_qwen7b": "RAG", "llm_zeroshot_qwen7b": "Zero-shot",
         "llm_qlora_qwen7b": "QLoRA", "llm_qlora_rag_qwen7b": "QLoRA+RAG"}


def short_name(exp):
    base = exp.removesuffix("_calibrated")
    return SHORT.get(base, base) + (" (cal.)" if exp.endswith("_calibrated") else "")


def load_metrics(tag):
    out = {}
    for exp in MODELS:
        p = ROOT / "results" / exp / f"metrics_test_{tag}.json"
        if p.exists():
            out[exp] = json.loads(p.read_text(encoding="utf-8"))
    return out


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("→", OUT / name)


def fig_main(m, tag):
    exps = [e for e in MODELS if e in m]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.38 * len(exps) + 1.2), sharey=True)
    y = np.arange(len(exps))[::-1]
    for ax, (key, title) in zip(axes, [("ndcg@10", "nDCG@10"), ("macro_f1", "macro-F1 (E/S/C/I)")]):
        vals = [m[e]["ranking"][key] if key in m[e]["ranking"] else m[e].get("classification", {}).get(key)
                for e in exps]
        for yi, e, v in zip(y, exps, vals):
            if v is None:
                ax.text(0.005, yi, "— (μόνο ranking)", va="center", fontsize=7, color=MUTED)
                continue
            ax.barh(yi, v, height=0.62, color=FAMILY[MODELS[e][1]][1])
            ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=7, color=INK)
        ax.set_title(title)
        ax.set_xlim(0, 1.0 if key == "ndcg@10" else 0.7)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [MODELS[e][0] for e in exps])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in FAMILY.values()]
    fig.legend(handles, [n for n, _ in FAMILY.values()], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Σύγκριση μοντέλων στο test_{tag}", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, f"main_{tag}.png")


def fig_f1_per_class(m, tag):
    exps = [e for e in MAIN if e in m and "classification" in m[e]]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    w = 0.8 / len(exps)
    x = np.arange(len(LABELS))
    for k, e in enumerate(exps):
        f1 = [m[e]["classification"]["f1_per_class"][lab] for lab in LABELS]
        ax.bar(x + (k - (len(exps) - 1) / 2) * w, f1, width=w * 0.92, color=FAMILY[MODELS[e][1]][1],
               alpha=1.0 if "qlora" in e else 0.55 + 0.1 * k, label=MODELS[e][0])
    ax.set_xticks(x, ["Exact", "Substitute", "Complement", "Irrelevant"])
    ax.set_ylabel("F1")
    ax.set_ylim(0, 0.75)
    ax.legend(ncol=3, loc="upper right")
    ax.set_title(f"F1 ανά κλάση (test_{tag})")
    save(fig, f"f1_per_class_{tag}.png")


def fig_confusion(m, tag):
    exps = [e for e in MAIN if e in m and "classification" in m[e]]
    fig, axes = plt.subplots(1, len(exps), figsize=(3.0 * len(exps), 3.1))
    for ax, e in zip(np.atleast_1d(axes), exps):
        cm = np.array(m[e]["classification"]["confusion_matrix"]["matrix"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.55 else INK)
        ax.set_xticks(range(4), LABELS)
        ax.set_yticks(range(4), LABELS)
        ax.set_xlabel("πρόβλεψη")
        ax.grid(False)
        ax.set_title(MODELS[e][0], fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("πραγματική ετικέτα")
    fig.suptitle(f"Confusion matrices (ποσοστό ανά γραμμή), test_{tag}", color=INK)
    fig.tight_layout()
    save(fig, f"confusion_{tag}.png")


def fig_by_source(m, tag):
    exps = [e for e in MAIN if e in m]
    srcs = ["other", "parse_pattern", "negations", "behavioral"]
    n = {s: m[exps[0]]["ranking_by_source"].get(s, {}).get("n_queries_ndcg", 0) for s in srcs}
    srcs = [s for s in srcs if n[s] >= 10]  # πολύ λίγα queries → δεν εμφανίζονται
    fig, ax = plt.subplots(figsize=(8, 3.2))
    w = 0.8 / len(exps)
    x = np.arange(len(srcs))
    for k, e in enumerate(exps):
        v = [m[e]["ranking_by_source"][s]["ndcg@10"] for s in srcs]
        ax.bar(x + (k - (len(exps) - 1) / 2) * w, v, width=w * 0.92, color=FAMILY[MODELS[e][1]][1],
               alpha=1.0 if "qlora" in e else 0.55 + 0.1 * k, label=MODELS[e][0])
    ax.set_xticks(x, [f"{s}\n(n={n[s]})" for s in srcs])
    ax.set_ylabel("nDCG@10")
    ax.set_ylim(0.4, 0.9)
    ax.legend(ncol=3, loc="upper right", fontsize=7)
    ax.set_title(f"nDCG@10 ανά πηγή query (test_{tag})")
    save(fig, f"ndcg_by_source_{tag}.png")


def fig_significance(tag):
    rows = []
    for metric, suffix in [("nDCG@10", ""), ("macro-F1", "_macro_f1")]:
        p = ROOT / "results" / f"significance_test_{tag}{suffix}.csv"
        if p.exists():
            rows += [{**r, "metric_name": metric} for r in pd.read_csv(p).to_dict("records")]
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.4 * df.groupby("metric_name").size().max() + 1.3))
    for ax, (metric, d) in zip(axes, df.groupby("metric_name", sort=False)):
        d = d.reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for yi, r in zip(y, d.itertuples()):
            sig = r.p_value < 0.05
            col = LABEL_COLORS["E"] if sig else MUTED
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=col, lw=2)
            ax.plot(r.delta, yi, "o", color=col, ms=6)
            ptxt = "p<0.001" if r.p_value < 0.001 else f"p={r.p_value:.3f}"
            ax.text(max(r.ci_high, 0) + 0.003, yi, ptxt, va="center", fontsize=7, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_yticks(y, [f"{short_name(r.A)} − {short_name(r.B)}" for r in d.itertuples()], fontsize=7)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Δ {metric} (95% CI, paired bootstrap)")
    fig.tight_layout()
    save(fig, f"significance_{tag}.png")


def fig_qlora_loss():
    p = ROOT / "results" / "llm_qlora_qwen7b" / "train_history.json"
    if not p.exists():
        return
    h = pd.DataFrame(json.loads(p.read_text()))
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(h["step"] + 1, h["loss"], color=LABEL_COLORS["E"], lw=2, marker="o", ms=4)
    ax.set_xlabel("optimizer step (batch 16)")
    ax.set_ylabel("cross-entropy (E/S/C/I)")
    ax.set_title("Εκπαίδευση QLoRA: loss (μέσος όρος ανά 10 steps)")
    save(fig, "qlora_loss.png")


def fig_learning_curve(tag):
    pts = []
    for d in (ROOT / "results").glob("llm_qlora_qwen7b*_calibrated"):
        mm = re.fullmatch(r"llm_qlora_qwen7b(?:_n(\d+))?_calibrated", d.name)
        p = d / f"metrics_test_{tag}.json"
        if mm and p.exists():
            r = json.loads(p.read_text())
            pts.append({"n": int(mm.group(1) or r.get("train_pairs", 2000)), "ndcg@10": r["ranking"]["ndcg@10"],
                        "macro_f1": r["classification"]["macro_f1"]})
    if len(pts) < 2:
        return
    df = pd.DataFrame(pts).sort_values("n")
    ref = load_metrics(tag)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, key, title in [(axes[0], "ndcg@10", "nDCG@10"), (axes[1], "macro_f1", "macro-F1")]:
        ax.plot(df["n"], df[key], color=LABEL_COLORS["E"], lw=2, marker="o", ms=6, label="Qwen 7B QLoRA")
        for e, ls in [("cross_encoder_minilm", "--"), ("llm_zeroshot_qwen7b_calibrated", ":")]:
            if e in ref:
                v = ref[e]["ranking"][key] if key in ref[e]["ranking"] else ref[e]["classification"][key]
                ax.axhline(v, color=FAMILY[MODELS[e][1]][1], ls=ls, lw=1.5, label=MODELS[e][0])
        ax.set_xscale("log")
        ax.set_xticks(df["n"], [str(n) for n in df["n"]])
        ax.minorticks_off()
        ax.set_xlabel("ζεύγη εκπαίδευσης (log)")
        ax.set_title(title)
    axes[1].legend(fontsize=7)
    fig.suptitle(f"Καμπύλη μάθησης QLoRA (test_{tag})", color=INK)
    fig.tight_layout()
    save(fig, "learning_curve.png")


def fig_case_study(tag, case="electronics"):
    a, b = load_metrics(tag), load_metrics(case)
    exps = [e for e in MODELS if e in a and e in b and (MODELS[e][1] != "baseline" or e == "bm25_text")]
    if not exps:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(exps) + 1.3), sharey=True)
    y = np.arange(len(exps))[::-1]
    for ax, key, title in [(axes[0], "ndcg@10", "nDCG@10"), (axes[1], "macro_f1", "macro-F1")]:
        for yi, e in zip(y, exps):
            for off, m, alpha, lbl in [(0.18, a, 0.45, f"test_{tag}"), (-0.18, b, 1.0, case)]:
                v = m[e]["ranking"].get(key, m[e].get("classification", {}).get(key))
                if v is not None:
                    ax.barh(yi + off, v, height=0.34, color=FAMILY[MODELS[e][1]][1], alpha=alpha)
                    ax.text(v + 0.005, yi + off, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [MODELS[e][0] for e in exps])
    fig.suptitle(f"Διαφανές = test_{tag} (όλες οι κατηγορίες) · συμπαγές = {case}", color=INK, fontsize=9)
    fig.tight_layout()
    save(fig, "case_study.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="q500")
    args = parser.parse_args()
    style()
    m = load_metrics(args.subset)
    fig_main(m, args.subset)
    fig_f1_per_class(m, args.subset)
    fig_confusion(m, args.subset)
    fig_by_source(m, args.subset)
    fig_significance(args.subset)
    fig_qlora_loss()
    fig_learning_curve(args.subset)
    fig_case_study(args.subset)


if __name__ == "__main__":
    main()
