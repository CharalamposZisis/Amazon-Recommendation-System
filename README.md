# Product-Search-Recommendation-System
Research project comparing fine-tuned LLMs and Retrieval-Augmented Generation for intelligent product search, ranking, and recommendations based on Amazon datasets.

Τα μοντέλα εκπαιδεύονται και αξιολογούνται σε **όλες** τις κατηγορίες προϊόντων του ESCI.
Επιπλέον, συγκεκριμένες κατηγορίες (αρχικά **Electronics**) μελετώνται ως case studies,
με ξεχωριστή αξιολόγηση στο αντίστοιχο υποσύνολο.

## Demo

![Demo του ψηφιακού βοηθού](docs/demo.gif)

Ο ψηφιακός βοηθός (Qwen 2.5 7B + QLoRA, `app/streamlit_app.py`) σε πραγματική χρήση: αίτημα, συνέχεια της συζήτησης
(«and they should be waterproof»), αίτημα με άρνηση και διευκρινιστική ερώτηση.
[Βίντεο σε καλύτερη ποιότητα (MP4)](docs/demo.mp4).

- Η εγγραφή έγινε **αυτόματα**, χωρίς επιλογή «καλών» απαντήσεων: headless browser σε Kaggle T4
  (`notebooks/kaggle_08_english_assistant.ipynb`, `app/record_demo.py`), ένα μόνο τρέξιμο.
- **Οι αναμονές έχουν συντομευτεί.** Πραγματικός χρόνος ανά απάντηση στο T4: ~40–64 δευτερόλεπτα· οι ακριβείς τιμές στο
  `docs/demo_cuts.json`. Το βίντεο είναι επίσης επιταχυμένο ×1.25.
- Οι απαντήσεις είναι στα αγγλικά (`reply_language: en`)· ο βοηθός καταλαβαίνει και ελληνικά μηνύματα.
- Ορατή αδυναμία, όπως καταγράφηκε: στο «iphone 13 case without magnet» μία από τις 5 θήκες έχει μαγνήτη
  (η άρνηση παραμένει το πιο δύσκολο είδος query, βλ. αποτελέσματα).

| ![](docs/screens/01_headphones.png) | ![](docs/screens/02_waterproof.png) |
| ![](docs/screens/03_iphone_without_magnet.png) | ![](docs/screens/04_clarification.png) |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Πηγές δεδομένων

Η εργασία χρησιμοποιεί δύο δημόσια datasets της Amazon. Κανένα αρχείο δεδομένων δεν
μπαίνει στο git· κατεβαίνουν με τις εντολές παρακάτω.

### 1. Shopping Queries Dataset (ESCI) — Amazon Science
- **Τι είναι:** πραγματικές αναζητήσεις χρηστών του Amazon, η καθεμία με 16–40 υποψήφια
  products και ανθρώπινη ετικέτα σχετικότητας για κάθε ζεύγος:
  **E**xact, **S**ubstitute, **C**omplement, **I**rrelevant. Γλώσσες/χώρες: us, es, jp.
- **Πηγή:** https://github.com/amazon-science/esci-data (Apache-2.0)
- **Αναφορά:** Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for
  Improving Product Search*, 2022, arXiv:2206.06588
- **Αρχεία:** `shopping_queries_dataset_examples.parquet` (ζεύγη query–product + ετικέτα, split),
  `shopping_queries_dataset_products.parquet` (title, description, bullet points, brand, color),
  `shopping_queries_dataset_sources.csv` (πηγή κάθε query).
- **Χρήση στην εργασία:** ο πυρήνας του benchmark — εκπαίδευση και αξιολόγηση ranking/ταξινόμησης E/S/C/I.
  Δεν περιέχει κατηγορία ούτε τιμή προϊόντος.

### 2. Amazon Reviews 2023 — McAuley Lab (UCSD)
- **Τι είναι:** reviews και metadata προϊόντων Amazon, χωρισμένα σε 33 κατηγορίες.
  Τα metadata έχουν, μεταξύ άλλων, κατηγορίες, τιμή, store, βαθμολογίες.
- **Πηγή:** https://amazon-reviews-2023.github.io
  (αρχεία: `raw/meta_categories/meta_<Category>.jsonl.gz`· έχει κατέβει το `Electronics`, ~1.3GB συμπιεσμένο)
- **Αναφορά:** Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024, arXiv:2403.03952
- **Χρήση στην εργασία:** (α) υποσύνολα του ESCI ανά κατηγορία (case studies), με join
  `product_id` (ESCI) ↔ `parent_asin` (Amazon 2023)· (β) αργότερα, reviews ως evidence για το RAG.

## Δεδομένα (ESCI)

1. Κατέβασμα του [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) μέσα στο `data/esci_data/`:
   ```bash
   cd data/esci_data
   git clone https://github.com/amazon-science/esci-data.git
   cd esci-data && git lfs install && git lfs pull
   ```
2. Δημιουργία των splits (merge examples–products, φίλτρο `small_version`/`us`, val 10% ανά `query_id`, seed 42):
   ```bash
   python -m src.data --config configs/data.yaml
   ```
   Έξοδος: `data/processed/esci_small_us/{train,val,test}.parquet` και `split_info.json` (μεγέθη και κατανομή ετικετών).

## Δεδομένα (Amazon Reviews 2023 — metadata ανά κατηγορία)

Streaming λήψη (το .jsonl.gz δεν γράφεται στον δίσκο) και αποθήκευση μόνο των στηλών
`parent_asin, title, main_category, categories, store, price, average_rating, rating_number`.
Οι κατηγορίες ορίζονται στο `configs/data.yaml` (`amazon_meta.categories`):
```bash
python -m src.meta --config configs/data.yaml               # όλες του config (τώρα: Electronics)
python -m src.meta --category Cell_Phones_and_Accessories   # ή μία συγκεκριμένη
```
Έξοδος: `data/amazon_reviews/meta_<Category>_slim.parquet`.

## EDA

EDA σε όλο το ESCI (όλα τα locales, small και large version):
```bash
python -m src.eda --config configs/data.yaml
```
Έξοδος στο `results/eda/esci_full/`: `summary.json`, πίνακες csv και γραφήματα png
(κατανομή ετικετών, υποψήφια ανά query, μήκος query, πηγή query, missing πεδία).
Χρειάζεται ~6GB RAM.

Η ίδια ανάλυση με επεξηγήσεις, παράδειγμα query και γραφήματα inline:
`notebooks/01_eda_esci_full.ipynb` (καλεί τις συναρτήσεις του `src/eda.py`).

### Υποσύνολα ανά κατηγορία (case studies)

Join ESCI `product_id` ↔ `meta_<Category>` `parent_asin`, coverage, sanity check
και EDA στα queries της κατηγορίας (απαιτεί `src.data` και `src.meta` για την κατηγορία):
```bash
python -m src.category_subset --category Electronics
```
Έξοδος στο `results/eda/categories/<category>/`· notebook: `notebooks/02_eda_category_subset.ipynb`
(η κατηγορία ορίζεται στη μεταβλητή `CATEGORY` στην αρχή).

Το script γράφει και τα υποσύνολα του case study `configs/subsets/{val,test}_electronics.json`
(ορισμός: «≥50% των E products του query στο meta», 54 val / 279 test queries).

> **Περιορισμός (Electronics):** το join μέσω ASIN βρίσκει μόνο ~2.5% των ESCI products και, σε
> προφανώς-electronics queries, μόνο ~30% των E products. Άρα το υποσύνολο είναι «queries όπου
> τα σωστά προϊόντα είναι αναγνωρίσιμα electronics», όχι όλα τα electronics queries.

## Αξιολόγηση (κοινή για όλα τα μοντέλα)

Κάθε μοντέλο γράφει ένα αρχείο predictions με στήλες `query_id, product_id, score`
(και προαιρετικά `pred_label` ∈ {E,S,C,I}). Οι μετρικές υπολογίζονται **μόνο** από το `src/evaluate.py`:
```bash
python -m src.evaluate --predictions results/<exp>/predictions_test.parquet --split test
```
- **nDCG@k**: graded gains E=1, S=0.1, C=0.01, I=0 (όπως στο paper του ESCI). Τα queries με μόνο I εξαιρούνται.
- **MRR, Recall@k**: σχετικό = E.
- **Accuracy, macro-F1, F1 ανά κλάση, confusion matrix**: όταν υπάρχει `pred_label`.
- Οι ισοβαθμίες στο score σπάνε τυχαία με seed. Υπάρχει και ανάλυση ανά πηγή query (`ranking_by_source`).

## Baselines (re-ranking των υποψηφίων κάθε query)

BM25 (k1=1.2, b=0.75), TF-IDF (cosine) και random, είτε μόνο με τον τίτλο (`*_title`) είτε με
τίτλο+brand+color+bullets+description (`*_text`). Το IDF υπολογίζεται σε όλο τον κατάλογο small-us, χωρίς ετικέτες.
```bash
for c in random bm25_title bm25_text tfidf_title tfidf_text; do
  python -m src.baselines --config configs/$c.yaml
done
python -m src.report --split test     # → results/summary_test.csv
```
Baselines ταξινόμησης E/S/C/I (`src/classifiers.py`):
- `majority`: πάντα η πιο συχνή κλάση του train (E).
- `logreg_lexical` / `logreg_lexical_balanced`: Logistic Regression σε TF-IDF του query, του τίτλου και των
  κοινών τους όρων, μαζί με BM25, overlap και μήκη, χωρίς ή με `class_weight=balanced`. Vectorizer και scaler
  γίνονται fit μόνο στο train και το C επιλέγεται με macro-F1 στο val. Το ranking score είναι
  P(E) + 0.1·P(S) + 0.01·P(C).
```bash
for c in majority logreg_lexical logreg_lexical_balanced; do
  python -m src.classifiers --config configs/$c.yaml
done
```

## Πειράματα σε GPU (Google Colab)

Τα μοντέλα με transformers τρέχουν στο Colab, χωρίς καμία εγκατάσταση τοπικά. Τα πακέτα τους είναι στο `requirements-gpu.txt`.
- `src/dense.py`: dense re-ranking χωρίς εκπαίδευση, με cosine query–product (`dense_minilm`, `dense_bge`).
- `src/cross_encoder.py`: fine-tuned cross-encoder για E/S/C/I (`cross_encoder_minilm`). Επιλογή epoch με
  macro-F1 στο val· ranking score = expected gain.

- `src/llm_rag.py`: **LLM + RAG** χωρίς εκπαίδευση (Qwen 2.5 7B, 4-bit). Το prompt έχει τους ορισμούς E/S/C/I,
  τα στοιχεία του προϊόντος και k λυμένα παραδείγματα από το train (retrieval με BM25 στα queries και TF-IDF στους
  τίτλους). Με `k_examples: 0` γίνεται zero-shot (ablation). Η ετικέτα βγαίνει από την πιθανότητα του επόμενου token
  για E/S/C/I. Η εκδοχή `_calibrated` προσθέτει μετατοπίσεις ανά κλάση, που επιλέγονται στο val.
  Notebook: `notebooks/colab_02_llm_rag.ipynb`.
- `src/qlora.py`: **QLoRA fine-tuning** του ίδιου LLM (`llm_qlora_qwen7b`). Ίδιο prompt με το zero-shot· εκπαιδεύονται μόνο
  πίνακες LoRA (r=16) πάνω στο παγωμένο 4-bit μοντέλο, σε 2.000 ζεύγη του train (δειγματοληψία ∝ 1/√συχνότητα κλάσης).
  Loss: cross-entropy στα 4 logits E/S/C/I της θέσης απάντησης, δηλαδή εκεί που διαβάζει και η αξιολόγηση. Calibration στο val όπως πριν.
  Ο adapter γράφεται στο `results/llm_qlora_qwen7b/adapter/` (εκτός git)· με `--adapter` η εκπαίδευση παραλείπεται.
  Notebook: `notebooks/colab_03_qlora.ipynb`.
- **Ψηφιακός βοηθός (chat)**: `src/assistant.py` (λογική) και `app/streamlit_app.py` (interface), config `configs/assistant.yaml`.
  Ανά μήνυμα: (1) το LLM μετατρέπει το αίτημα σε αγγλική αναζήτηση (πλήρη για την κατάταξη, χωρίς τις αρνήσεις για το BM25)
  ή κάνει διευκρινιστική ερώτηση, (2) BM25 στον κατάλογο του ESCI small-us (482.105 προϊόντα), (3) κατάταξη με το QLoRA μοντέλο
  (ίδιο prompt και offsets με το `llm_qlora_qwen7b_calibrated`), (4) εξήγηση μόνο από τα στοιχεία των προϊόντων.
  Ένα μοντέλο στη μνήμη· ο adapter ενεργοποιείται μόνο στην κατάταξη. Οι συνομιλίες γράφονται σε jsonl (για faithfulness).
  Colab: `notebooks/colab_04_assistant.ipynb` (adapter στο Google Drive, link μέσω cloudflared).
  Δοκιμή χωρίς interface: `python -m src.assistant --message "wireless earbuds for running" --message "και αδιάβροχα"`.
  Μόνο εκπαίδευση του adapter: `python -m src.qlora --config configs/llm_qlora_qwen7b.yaml --train-only`.
- **Σταθερά υποσύνολα** (`src/subsets.py`): τα LLMs αξιολογούνται σε 500 queries του test (`configs/subsets/test_q500.json`,
  seed 42) και 150 του val. Όλα τα άλλα μοντέλα ξαναβαθμολογούνται στο ίδιο υποσύνολο από τα predictions τους:
  `python -m src.report --split test --subset configs/subsets/test_q500.json` → `results/summary_test_q500.csv`.

- **Στατιστική σημαντικότητα** (`src/significance.py`): paired bootstrap (10.000 δείγματα queries) στη διαφορά δύο
  μοντέλων σε nDCG@10 ανά query, με 95% CI και p-value:
  `python -m src.significance --split test --subset configs/subsets/test_q500.json --pairs llm_zeroshot_qwen7b:cross_encoder_minilm`
  → `results/significance_test_q500.csv`. Χρειάζεται τα predictions των μοντέλων τοπικά.
  Με `--metric macro_f1` ο έλεγχος γίνεται στο macro-F1 (άθροισμα των confusion matrices των queries κάθε δείγματος)
  → `results/significance_test_q500_macro_f1.csv`.

- **Case study Electronics** (`src/llm_subset.py`): τα ήδη αξιολογημένα LLMs (ίδια offsets, ίδιος adapter) τρέχουν στα
  279 test queries της κατηγορίας· γράφουν `predictions_test_electronics.parquet` και `timing_test_electronics.json`.
  Τα `src.report`/`src.significance` με `--subset configs/subsets/test_electronics.json` τα προτιμούν αυτόματα.
- **Faithfulness των εξηγήσεων** (`src/faithfulness.py`, config `configs/faithfulness.yaml`): ο βοηθός απαντά σε 40 queries του
  test_q500 + 10 ελληνικά αιτήματα με δύο εκδοχές του prompt εξήγησης (`basic`, `strict`) πάνω στα ίδια προϊόντα·
  LLM-as-judge κρίνει κάθε ισχυρισμό (SUPPORTED / UNSUPPORTED / CONTRADICTED), συν έλεγχοι για λάθος ετικέτα, ανύπαρκτο
  προϊόν και γλώσσα. `summary` → `results/faithfulness/summary.json` και `manual_check.csv` για ανθρώπινο έλεγχο
  (μετά `summary --agreement results/faithfulness/manual_check.csv` → συμφωνία judge–ανθρώπου, Cohen's κ).
  Colab: `notebooks/colab_05_case_study_faithfulness.ipynb` (μαζί με το case study).
- **Ablations (προαιρετικά)**: καμπύλη μάθησης QLoRA (`--train-pairs 500/1000/4000` → `llm_qlora_qwen7b_n<N>`) και QLoRA + RAG
  (`configs/llm_qlora_rag_qwen7b.yaml`· στην εκπαίδευση εξαιρείται το ίδιο query από τα παραδείγματα).
  Colab: `notebooks/colab_06_ablations.ipynb` (ένα πείραμα ανά session, αποθήκευση στο Drive).
- **Kaggle** (εναλλακτική όταν το Colab δεν δίνει GPU· 30 ώρες GPU/εβδομάδα): `notebooks/kaggle_05_case_study_faithfulness.ipynb`,
  `notebooks/kaggle_06_ablations.ipynb`. Accelerator GPU T4 x2 (χρησιμοποιείται μία), Internet On, ο adapter ως Kaggle Dataset (Input),
  εκτέλεση με Save & Run All (Commit) και αποτελέσματα στο Output.
- **Kaggle 04** (`notebooks/kaggle_04_assistant.ipynb`): ο βοηθός ως εφαρμογή chat (Streamlit + δημόσιο link cloudflared) για
  στιγμιότυπα/demo. Εδώ **όχι** Commit: Run All μέσα στο ανοιχτό notebook. Εφεδρικό κελί που δείχνει τις ίδιες συνομιλίες σε
  μορφή chat μέσα στο notebook, αν το link δεν ανοίγει.
- **Demo βίντεο και στιγμιότυπα, αυτόματα** (`notebooks/kaggle_07_demo_video.ipynb`, Commit): ένας headless browser
  (Playwright) ανοίγει την εφαρμογή, γράφει μόνος του τα μηνύματα και καταγράφει βίντεο + στιγμιότυπα
  (`app/record_demo.py` → `demo.webm`, `timeline.json`, `screens/`). Τοπικά, `python app/edit_demo.py --src demo.webm
  --timeline timeline.json --out docs/demo` κόβει τις αναμονές του μοντέλου (κρατά την αρχή του spinner) και βγάζει
  `docs/demo.mp4` + `docs/demo.gif` + `docs/demo_cuts.json` με την πραγματική διάρκεια κάθε αναμονής (θέλει ffmpeg).
- **Γλώσσα απαντήσεων** (2026-12-07): η εφαρμογή απαντά πλέον **πάντα στα αγγλικά** (`reply_language: en` στο
  `configs/assistant.yaml`· καταλαβαίνει και ελληνικά μηνύματα). Λόγος: στις ελληνικές εξηγήσεις το Qwen 7B μεταφράζει
  τεχνικούς όρους σε ακατανόητες φράσεις (βλ. παλιό demo). Η 1η αξιολόγηση faithfulness κρατά τη συμπεριφορά της
  (`reply_language: auto` στο `configs/faithfulness.yaml`, ίδια αποτελέσματα)· η αγγλική εκδοχή αξιολογείται χωριστά με
  `configs/faithfulness_en.yaml` → `results/faithfulness_en/`. Το UI της εφαρμογής είναι επίσης στα αγγλικά.
  Οι οδηγίες γλώσσας μπαίνουν **μόνο σε ελληνικά μηνύματα**· τα αγγλικά μηνύματα παίρνουν ακριβώς τα prompts της 1ης
  αξιολόγησης (επαληθευμένο: ίδιες απαντήσεις στα 40/40 αγγλικά αιτήματα).
  Αποτελέσματα (strict, judge Qwen 7B), ελληνικά αιτήματα: ισχυρισμοί SUPPORTED 80.6% → **84.0%**, πιστές προτάσεις
  48.4% → **61.7%**, σωστή γλώσσα 87.5% → 100%, λάθος ετικέτες 0 → 0 (10 αιτήματα· στην αγγλική εκδοχή και τα 10 οδήγησαν
  σε αναζήτηση, στην παλιά τα 2 σε διευκρινιστική ερώτηση). Σύνολο 50 αιτημάτων: SUPPORTED 88.6% → 88.5%, πιστές
  προτάσεις 62.1% → 63.4%. Μικρό δείγμα (10 ελληνικά), άρα ενδεικτικό.
  Παρατήρηση: μια 1η απόπειρα που πρόσθετε την οδηγία γλώσσας σε **όλα** τα μηνύματα άλλαξε την αναζήτηση σε 11/40
  αγγλικά αιτήματα και έριξε τη faithfulness τους (SUPPORTED 89.8% → 86.1%)· τα μικρά LLMs είναι ευαίσθητα ακόμα και
  σε μία πρόταση του prompt.
- **Σύγκριση με τη βιβλιογραφία** (`src/published.py` → `results/published_comparison.csv`): πλήρες nDCG (σε όλη τη λίστα, όπως
  το Task 1 του KDD Cup 2022) και micro-F1 (= accuracy) για τα δικά μας μοντέλα, δίπλα στους αριθμούς των Reddy et al. 2022,
  Zhang et al. 2022 και Palen-Michel et al. 2024, με σημείωση συγκρισιμότητας ανά γραμμή. Ο δικός μας cross-encoder
  (ίδιο αρχικό μοντέλο με το baseline του paper) δίνει πλήρες nDCG 0.866 στο test US· το paper 0.857 στο public test US.

Αποτελέσματα Kaggle 05 (2026-12-01, Tesla T4):
- **Electronics** (279 test queries, 4.687 ζεύγη, `results/summary_test_electronics.csv`): QLoRA cal nDCG@10 0.7750 /
  macro-F1 0.5258 · cross-encoder 0.7738 / 0.5421 · zero-shot 0.7589 / 0.3175 · RAG 0.7359 / 0.3434 · bge 0.7366 · bm25 0.7011.
  Bootstrap (`results/significance_test_electronics*.csv`): QLoRA − cross-encoder nDCG +0.001 (p≈0.91), macro-F1 −0.016 (p≈0.30)
  → ισοπαλία· QLoRA − zero-shot +0.019 (p≈0.02)· zero-shot − RAG +0.023 (p≈0.02). Ίδια εικόνα με το test_q500.
- Έλεγχος συνέπειας: στα 190 κοινά ζεύγη με το test_q500, QLoRA/zero-shot δίνουν ίδια scores με το Colab (|Δ| ≤ 0.026).
  Στο RAG διαφέρει ένα query («sanus blt2-b1»): καμία κοινή λέξη με train query → όλες οι BM25 ομοιότητες 0 →
  το `argsort` διαλέγει αυθαίρετα παραδείγματα (εξαρτάται από την έκδοση numpy). Περιορισμός αναπαραγωγιμότητας του RAG.
- Χρόνος πρόβλεψης (`results/cost.csv`): zero-shot 3.2 ζεύγη/s, QLoRA 2.5, RAG 2.0 (~590 έναντι ~369 tokens/prompt).
- **Faithfulness** (`results/faithfulness/summary.json`, 48 απαντήσεις ανά εκδοχή, judge Qwen 7B):
  ισχυρισμοί SUPPORTED basic 79.6% → strict 88.6%· πιστές προτάσεις 39.5% → 62.1%· προτάσεις με λάθος ετικέτα 29 → 0·
  απαντήσεις με ≥1 μη τεκμηριωμένο ισχυρισμό 93.8% → 85.4% (paired bootstrap −0.083, CI [−0.21, +0.02], p≈0.19, όχι σημαντικό)·
  ανύπαρκτα προϊόντα 0· σωστή γλώσσα στα ελληνικά 100% → 87.5%· χρόνος εξήγησης 16.4s → 21.4s.
Αποτελέσματα Kaggle 06, 1ο τρέξιμο (2026-12-04, καμπύλη μάθησης QLoRA στο test_q500, calibrated):
- nDCG@10: 500 ζεύγη 0.7744 · 1.000 ζεύγη 0.7667 · 2.000 ζεύγη 0.7771. macro-F1: 0.4467 · 0.5089 · 0.5270.
- Bootstrap (`results/significance_test_q500*_learning_curve.csv`): στο ranking 2.000 − 500 +0.003 (p≈0.59, ισοπαλία),
  2.000 − 1.000 +0.010 (p≈0.03)· στο macro-F1 2.000 − 500 +0.080, 2.000 − 1.000 +0.018 (p<0.01).
  Ήδη με 500 ζεύγη (εκπαίδευση ~10 λεπτά) το QLoRA ξεπερνά zero-shot (+0.011, p≈0.01) και cross-encoder (+0.019, p≈0.01)
  στο nDCG@10, αλλά όχι στο macro-F1 (−0.077 από τον cross-encoder).
- Ερμηνεία: η κατάταξη «μαθαίνεται» με λίγα παραδείγματα· η διάκριση των 4 κλάσεων (κυρίως του C) θέλει περισσότερα.
  Η πτώση στα 1.000 είναι μέσα στη διακύμανση ενός μόνο τρεξίματος ανά μέγεθος (ένα seed).
  Σχήμα: `results/figures/learning_curve.png`.
- **4.000 ζεύγη** (Kaggle 06, 2026-12-06, εκπαίδευση 90 λεπτά): nDCG@10 **0.7910**, macro-F1 **0.5425**, MRR 0.844, acc 0.570.
  4.000 − 2.000: nDCG +0.014 (p≈0.001), macro-F1 +0.016 (p≈0.03). 4.000 − cross-encoder: nDCG +0.036 (p<0.001),
  macro-F1 +0.019 (CI [−0.003, +0.042], p≈0.095, όχι σημαντικό). Η καμπύλη δεν έχει κορεστεί στα 4.000.
- **QLoRA + RAG** (Kaggle 06, 2026-12-06· εκπαίδευση με τα 4 ανακτημένα παραδείγματα στο prompt, εξαίρεση ίδιου query,
  2.000 ζεύγη, 60 λεπτά): calibrated nDCG@10 **0.7848**, macro-F1 **0.5430** (F1 E .608 / S .566 / C .478 / I .521).
  Bootstrap (`results/significance_test_q500*_qlora_rag.csv`): − QLoRA nDCG +0.008 (p≈0.18, ισοπαλία), macro-F1 +0.016
  (p≈0.03)· − RAG χωρίς εκπαίδευση nDCG +0.042, macro-F1 +0.146 (p<0.001)· − cross-encoder nDCG +0.030 (p<0.001),
  macro-F1 +0.020 (p≈0.10). Δηλαδή τα ανακτημένα παραδείγματα **βλάπτουν χωρίς εκπαίδευση αλλά βοηθούν λίγο (στο F1)
  όταν το μοντέλο εκπαιδευτεί να τα χρησιμοποιεί**· κόστος: ~542 έναντι ~349 tokens/prompt, 1.8 έναντι 2.5 ζεύγη/s.
- `src.significance --name <tag>` γράφει σε ξεχωριστό αρχείο αντί να αντικαταστήσει τον κύριο πίνακα.
- **Judge vs άνθρωπος** (`manual_check.csv`, 50 προτάσεις, ισορροπημένο δείγμα 25/25 κατά τον judge): συμφωνία 70%,
  Cohen's κ 0.40. Ο judge είναι αυστηρότερος (faithful 50% έναντι 76% του ανθρώπου): από τις 12 μη πιστές προτάσεις
  πιάνει τις 11, αλλά σημαδεύει και 14 πιστές (κυρίως αυτούσιες αντιγραφές του info) ως UNSUPPORTED. Άρα τα ποσοστά
  faithfulness του judge είναι **κάτω όριο**. Ο έλεγχος έγινε από τον συγγραφέα με υποβοήθηση LLM (πρόταση κρίσης και
  αιτιολογίας ανά πρόταση, στήλη `claude_faithful`)· οι τελικές τιμές συμπίπτουν 100% με τις προτάσεις, άρα το κ μετρά
  ουσιαστικά συμφωνία judge με υποβοηθούμενο άνθρωπο. Στο δείγμα: basic 10/24 μη πιστές, strict 2/26.

Ανάλυση αποτελεσμάτων (τοπικά, CPU):
- `python -m src.figures` → `results/figures/` (σύγκριση μοντέλων, F1 ανά κλάση, confusion matrices, nDCG ανά πηγή query,
  significance, loss QLoRA· καμπύλη μάθησης και case study όταν υπάρχουν τα αποτελέσματα).
- `python -m src.error_analysis` → `results/error_analysis/` (QLoRA vs cross-encoder: είδη λαθών, συμφωνία ανά ζεύγος,
  queries με τη μεγαλύτερη διαφορά, nDCG ανά μήκος query, δείγμα 60 λαθών για χειροκίνητη κατηγοριοποίηση).
- `python -m src.cost [--measure-cpu]` → `results/cost.csv`: μόνο μετρημένοι χρόνοι εκπαίδευσης/πρόβλεψης ανά μοντέλο
  (BM25/TF-IDF μετριούνται τοπικά με `--measure-cpu`). Οι LLMs καταγράφουν πλέον τον χρόνο σε `timing_<split>_<tag>.json`.

Ροή: Colab → **File → Upload notebook** → `notebooks/colab_01_dense_cross_encoder.ipynb` → Runtime: **T4 GPU** →
**Run all**. Το notebook κατεβάζει τον κώδικα (GitHub) και το ESCI, ξαναφτιάχνει τα ίδια splits (με έλεγχο ότι
βγαίνουν ίδια) και στο τέλος κατεβάζει το `results_colab01.zip` με τα metrics.

Έξοδος ανά πείραμα: `results/<exp>/metrics_{val,test}.json`, `config.yaml` και τα predictions
(τα predictions δεν μπαίνουν στο git). Τα `*_text` θέλουν ~7GB RAM.

## Δομή

```
app/        chat interface (Streamlit)
src/        κώδικας (data.py, eda.py, meta.py, category_subset.py, evaluate.py, baselines.py, classifiers.py, dense.py, cross_encoder.py, llm_rag.py, qlora.py, llm_subset.py, assistant.py, faithfulness.py, subsets.py, report.py, significance.py, figures.py, error_analysis.py, cost.py, published.py)
configs/    ένα yaml ανά πείραμα
notebooks/  EDA και παρουσίαση αποτελεσμάτων
results/    metrics και γραφήματα
data/       δεδομένα (εκτός git, εκτός από τα scripts λήψης)
```
