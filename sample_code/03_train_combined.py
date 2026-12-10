# ============================================================
# SAMPLE CODE 3 — Combining LIAR + ISOT and Training the Model
# AI XAI 1.0 | TF-IDF + Logistic Regression
# ============================================================

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
from sklearn.pipeline import Pipeline
import pickle

# ─── 1. LOAD LIAR ────────────────────────────────────────────
LIAR_BASE = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\liar_dataset\LIAR"
LIAR_COLS = ["id","label","statement","subject","speaker","job_title",
             "state","party","barely_true_ct","false_ct","half_true_ct",
             "mostly_true_ct","pants_fire_ct","context"]

liar_train = pd.read_csv(f"{LIAR_BASE}\\train.tsv", sep="\t",
                          header=None, names=LIAR_COLS, dtype=str)
liar_valid = pd.read_csv(f"{LIAR_BASE}\\valid.tsv", sep="\t",
                          header=None, names=LIAR_COLS, dtype=str)
liar_test  = pd.read_csv(f"{LIAR_BASE}\\test.tsv",  sep="\t",
                          header=None, names=LIAR_COLS, dtype=str)

LABEL_MAP = {"true":"REAL","mostly-true":"REAL",
             "half-true":"FAKE","barely-true":"FAKE",
             "false":"FAKE","pants-fire":"FAKE"}

for df in [liar_train, liar_valid, liar_test]:
    df["binary_label"] = df["label"].map(LABEL_MAP)
    df["text"] = df["statement"].fillna("")

liar_df = pd.concat([liar_train, liar_valid, liar_test], ignore_index=True)
liar_df = liar_df[["text","binary_label"]].rename(columns={"binary_label":"label"})
print(f"LIAR loaded: {len(liar_df):,} rows")

# ─── 2. LOAD ISOT ────────────────────────────────────────────
ISOT_BASE = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\isot_dataset\ISOT"

fake = pd.read_csv(f"{ISOT_BASE}\\Fake.csv")[["title","text"]]
true = pd.read_csv(f"{ISOT_BASE}\\True.csv")[["title","text"]]
fake["label"] = "FAKE"
true["label"] = "REAL"
isot_df = pd.concat([true, fake], ignore_index=True)

def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"^[A-Z\s,]+\(Reuters\)\s*[-–]\s*", "", t)
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"[^\x00-\x7F]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

isot_df["text"] = (isot_df["title"].apply(clean) + " " +
                   isot_df["text"].apply(clean))
isot_df = isot_df[["text","label"]]
print(f"ISOT loaded: {len(isot_df):,} rows")

# ─── 3. COMBINE DATASETS ─────────────────────────────────────
combined = pd.concat([liar_df, isot_df], ignore_index=True)
combined = combined.dropna(subset=["text","label"])
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nCombined: {len(combined):,} rows")
print(combined["label"].value_counts().to_string())

# ─── 4. TRAIN / TEST SPLIT ───────────────────────────────────
X = combined["text"]
y = combined["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

# ─── 5. BUILD PIPELINE (TF-IDF + LR) ─────────────────────────
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        sublinear_tf=True,       # Dampen high-frequency tokens
        ngram_range=(1, 2),      # Unigrams + bigrams
        max_features=100_000,    # Vocabulary cap
        min_df=2,                # Ignore very rare terms
        strip_accents="unicode",
        analyzer="word",
    )),
    ("clf", LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced", # Handle LIAR's slight class imbalance
        random_state=42,
    )),
])

print("\nTraining model...")
pipeline.fit(X_train, y_train)
print("Training complete.")

# ─── 6. EVALUATE ─────────────────────────────────────────────
y_pred = pipeline.predict(X_test)

print(f"\n=== Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}% ===\n")
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))

print("=== Confusion Matrix ===")
cm = confusion_matrix(y_test, y_pred, labels=["REAL","FAKE"])
print(f"         Pred REAL   Pred FAKE")
print(f"True REAL   {cm[0][0]:6}      {cm[0][1]:6}")
print(f"True FAKE   {cm[1][0]:6}      {cm[1][1]:6}")

# ─── 7. SAVE MODEL ───────────────────────────────────────────
MODEL_PATH = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\sample_code\combined_model.pkl"
with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)
print(f"\nModel saved -> {MODEL_PATH}")
