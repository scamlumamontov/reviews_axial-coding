import torch
import re
import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import traceback
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
from sentence_transformers import SentenceTransformer
import joblib
import catboost
from catboost import CatBoostClassifier, CatBoostRegressor
import sys, re, collections
import pandas as pd, numpy as np
import absa_report
from absa_report import build_report
import argparse
from pathlib import Path

"""
reviews = [
    "Came for lunch with my sister. We loved our Thai-style mains which were amazing with lots of flavour, very impressive for a vegetarian restaurant.",
    "service was below average and the chips were too terrible to finish.",
    "I was really excited about visiting Vega, and the mains were just fantastic, but the rest of the experience was really disappointing.",
    "When the waiter asked if everything was ok, we said we really didn't like the chips and he said 'That's funny, I love them' and that was it. He didn't offer us anything else or take them off our bill. Also, when we didn't leave a tip, he looked annoyed.",
]
"""

def load_reviews(path_str: str, column: str | None = None, txt_mode: str = "lines") -> list[str]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        raw = path.read_text(encoding="utf-8")
        if txt_mode == "whole":
            text = raw.strip()
            return [text] if text else []
        # Default: treat each non-empty line as a separate review
        return [line.strip() for line in raw.splitlines() if line.strip()]

    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Expected .txt, .csv, or .parquet")

    if df.empty:
        return []

    if column is None:
        # Try common column names first, otherwise fall back to the first column
        candidates = ["review_text", "review", "text", "reviews", "body", "content"]
        found = next((c for c in candidates if c in df.columns), None)
        column = found if found is not None else df.columns[0]

    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found. Available columns: {list(df.columns)}")

    series = df[column].dropna().astype(str).map(str.strip)
    return [s for s in series if s]


def parse_args():
    parser = argparse.ArgumentParser(description="Load reviews from .txt, .csv, or .parquet for ABSA reporting")
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Path to input file (.txt, .csv, or .parquet)",
    )
    parser.add_argument(
        "-c", "--column",
        default=None,
        help="Review text column name for CSV/Parquet (auto-detected or first column if omitted)",
    )
    parser.add_argument(
        "--txt-mode",
        choices=["lines", "whole"],
        default="lines",
        help="For .txt files: 'lines' treats each non-empty line as one review; 'whole' reads the file as a single review",
    )
    parser.add_argument(
        "-o", "--output",
        default="report_run",
        help="Output report path prefix (e.g., /content/drive/MyDrive/models/report_run)",
    )
    parser.add_argument(
        "--title",
        default="Review Report",
        help="Report title",
    )
    parser.add_argument(
        "--min-mentions",
        type=int,
        default=1,
        help="Minimum number of mentions required for a category",
    )
    return parser.parse_args()

args = parse_args()
reviews = load_reviews(args.input, column=args.column, txt_mode=args.txt_mode)
if not reviews:
    raise ValueError("В файле не найдено ни одного непустого отзыва.")

PATH_T5 = "scamlumamontov/google_t5_tuned"
PATH_ABSA = "scamlumamontov/absa_sentiment_tuned"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = ["NEG", "NEU", "POS"]
hf_token = None # Insert your token here if necessary

tok = AutoTokenizer.from_pretrained(PATH_ABSA, token=hf_token)
model_absa = AutoModelForSequenceClassification.from_pretrained(PATH_ABSA, token=hf_token).to(DEVICE)

@torch.no_grad()
def sentiment_for_pairs(sentence, pairs):
    if not pairs: return []
    enc = tok([sentence] * len(pairs), [f"{a} | {o}" for a, o in pairs],
              return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
    probs = model_absa(**enc).logits.softmax(-1).cpu().numpy()
    return [{"aspect": a, "opinion": o, "label": LABELS[p.argmax()], "confidence": float(p.max())}
            for (a, o), p in zip(pairs, probs)]

t5_tok = AutoTokenizer.from_pretrained(PATH_T5)
t5 = AutoModelForSeq2SeqLM.from_pretrained(PATH_T5).to(DEVICE).eval()

def parse_t5(s):
    if s.strip().lower() == "none": return []
    out = []
    for seg in s.split(";"):
        m = re.search(r"aspect (.+?) opinion (.+)", seg.strip())
        if m: out.append((m.group(1).strip().lower(), m.group(2).strip().lower()))
    return out

@torch.no_grad()
def t5_predict(data, bs=32):
    t5.eval(); out = []
    for i in range(0, len(data), bs):
        b = data[i:i+bs]
        enc = t5_tok(["extract pairs: " + x["text"] for x in b], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
        gen = t5.generate(**enc, max_new_tokens=96, num_beams=4)
        out += [parse_t5(s) for s in t5_tok.batch_decode(gen, skip_special_tokens=True)]
    return out

PATH_BGE = "nomic-ai/nomic-embed-text-v1.5"
bge = SentenceTransformer(PATH_BGE).to(DEVICE)

path_km = 'kmeans_10.joblib'
km = joblib.load(path_km)

path_logpca = 'logreg_pca_pipe.joblib'
path_cb = "catboost_model.cbm"


model_cb = CatBoostClassifier()
model_cb.load_model(path_cb)

#model_cb = joblib.load(path_logpca)

def to_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [re.sub(r"\s+", " ", re.sub(r"([.,!?;:])", r" \1 ", p)).strip() for p in parts if p.strip()]

sents = [(rid, s) for rid, r in enumerate(reviews) for s in to_sentences(r)]
pairs = t5_predict([{"text": s} for _, s in sents])

rows = []
for (rid, s), ps in zip(sents, pairs):
    for r in sentiment_for_pairs(s, ps):
        rows.append({"review_id": rid, "sentence": s, **r})
df = pd.DataFrame(rows)
uniq = df.aspect.unique()

emb = bge.encode(list(uniq), normalize_embeddings=True, batch_size=64)
if hasattr(emb, "cpu"):
    emb = emb.cpu().numpy()
emb = np.asarray(emb, dtype=km.cluster_centers_.dtype)
df["cluster"] = df.aspect.map(dict(zip(uniq, km.predict(emb))))

df["cluster"] = df.aspect.map(dict(zip(uniq, km.predict(emb))))

cluster_to_class_5 = {0: 0, 1: 2, 2: 3, 3: 0, 4: 0, 5: 0, 6: 0, 7: 1, 8: 0, 9: 0}
CLASS_NAMES = {
    0: "Dishes & Cuisine (блюда и кухни)",
    1: "Drinks & Bar (напитки)",
    2: "Ambiance & Space (атмосфера и интерьер)",
    3: "Service & Bills (сервис, персонал, счёт)",
    4: "Other / Mixed / Typos (смешанное и опечатки)",
}
df["class"] = df.cluster.map(lambda c: cluster_to_class_5.get(int(c), 4))
df["category"] = df["class"].map(CLASS_NAMES)

rev_emb = bge.encode(reviews, normalize_embeddings=True, batch_size=64)
cb_proba = model_cb.predict_proba(rev_emb)
cb_classes = list(model_cb.classes_)

def cb_label(c):
    return LABELS[int(c)] if isinstance(c, (int, np.integer)) else str(c)

reviews_df = pd.DataFrame({
    "review_id": range(len(reviews)),
    "review_text": reviews,
    "review_label": [cb_label(cb_classes[i]) for i in cb_proba.argmax(1)],
    "review_confidence": cb_proba.max(1),
})
for j, c in enumerate(cb_classes):
    reviews_df[f"p_{cb_label(c)}"] = cb_proba[:, j]

mean_proba = cb_proba.mean(0)
overall = {
    "label": cb_label(cb_classes[int(mean_proba.argmax())]),
    "confidence": float(mean_proba.max()),
    "distribution": {cb_label(c): float(p) for c, p in zip(cb_classes, mean_proba)},
    "counts": reviews_df.review_label.value_counts().to_dict(),
}

df = df.merge(reviews_df[["review_id", "review_label", "review_confidence"]], on="review_id", how="left")
df.attrs["overall_sentiment"] = overall
df.attrs["reviews_df"] = reviews_df


files = build_report(
    df,
    args.output,
    title=args.title,
    min_mentions=args.min_mentions,
    reviews_df=reviews_df,
)
print(files)