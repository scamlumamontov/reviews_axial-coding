# Aspect-Based Restaurant Review Analysis

End-to-end NLP pipeline that extracts `(aspect, opinion)` pairs from English restaurant reviews, predicts sentiment (`NEG` / `NEU` / `POS`) per pair, clusters aspects into thematic categories, estimates overall review sentiment, and generates HTML / Word reports with top opinions and highlighted example sentences.

**Live Demo (Hugging Face Spaces / ZeroGPU):** https://huggingface.co/spaces/scamlumamontov/restraunt-review-report

---

## Why Pair-Level ABSA?

A single review or sentence often combines praise and criticism (e.g., *"Great food but the service was dreadful!"*). Predicting a single sentiment label for the whole text hides granular signal — pair-level extraction and classification expose what specifically works or fails.

---

## Pipeline Architecture

1. **Sentence Splitting & Normalization** — splits reviews on `.` / `!` / `?` and spaces out punctuation in ASTE style.
2. **Pair Extraction (`flan-t5-base`, fine-tuned)** — generates `aspect <x> opinion <y>` sequences from `extract pairs: <sentence>` using beam search (`num_beams=4`, `max_new_tokens=96`), parsed into `(aspect, opinion)` pairs.
3. **Pair Sentiment (`twitter-roberta-base-sentiment-latest`, fine-tuned — Variant C)** — takes `sentence [SEP] aspect | opinion` and predicts `NEG`, `NEU`, or `POS` using class-weighted cross-entropy (best checkpoint selected by dev macro-F1).
4. **Aspect Grouping (`nomic-embed-text-v1.5` + `KMeans`)** — encodes unique aspects into embeddings, clusters with `KMeans(n_clusters=10, random_state=42)`, and maps clusters into 5 report categories:
   - *Dishes & Cuisine* (merged food/cuisine/dish clusters)
   - *Drinks & Bar*
   - *Ambiance & Space*
   - *Service & Bills*
   - *Other / Mixed / Typos* (default / fallback)
5. **Overall Review Sentiment (`CatBoostClassifier`)** — classifies whole-review embeddings (`768`-dim) trained on Yelp review star ratings (`1–2` $\rightarrow$ `NEG`, `3` $\rightarrow$ `NEU`, `4–5` $\rightarrow$ `POS`).
6. **Report Generation (`absa_report.py`)** — builds HTML and Word reports with category counts, tone indices, frequent opinions (e.g., `slow ×4`), and highlighted sentences (underlined aspect, colored opinion span).

---

## Evaluation & Benchmarks

### Pair Extraction (ASTE-Data-V2 `14res` test split: 492 sentences, 994 pairs)

| Approach | Strict F1 | Soft F1 | Notes |
| :--- | :---: | :---: | :--- |
| spaCy + dependency rules | 0.51 | 0.63 | Fast rule baseline; splits spans like *"top notch"* |
| Qwen2.5-1.5B-Instruct (8-shot) | 0.44 | 0.61 | Prompted baseline with structured output constraints |
| **Fine-tuned `flan-t5-base`** | **0.68** | **0.76** | Selected model; evaluated with paired bootstrap over sentences |

### Pair Sentiment (Variant C on `14res` test pairs)

- **Accuracy:** `0.929` | **Macro-F1:** `0.735` (vs. zero-shot sentence baseline `0.871` acc / `0.686` macro-F1 and fine-tuned pair-only `0.883` acc / `0.697` macro-F1).
- **Error pattern:** Strong recall on `NEG` (`144 / 155`) and `POS` (`764 / 773`); `NEU` is the hardest class (`15 / 66` recall, with many neutral pairs predicted as `POS`).

### Overall Review Sentiment (`CatBoostClassifier` on 10,092 validation reviews)

- **Validation Accuracy:** `0.87` | **Macro-F1:** `0.77` (`NEG` F1: `0.86`, `NEU` F1: `0.52`, `POS` F1: `0.94`).

---

## Artifacts & Models

- **Pair extraction model:** [`scamlumamontov/google_t5_tuned`](https://huggingface.co/scamlumamontov/google_t5_tuned) (base: `google/flan-t5-base`)
- **Pair sentiment model:** [`scamlumamontov/absa_sentiment_tuned`](https://huggingface.co/scamlumamontov/absa_sentiment_tuned) (base: `cardiffnlp/twitter-roberta-base-sentiment-latest`)
- **Aspect / review embeddings:** `nomic-ai/nomic-embed-text-v1.5`
- **Local artifacts:** `kmeans_10.joblib`, `catboost_model.cbm`, `absa_report.py`

---

## Quickstart (CLI)

Install dependencies:

```bash
pip install -r requirements.txt
