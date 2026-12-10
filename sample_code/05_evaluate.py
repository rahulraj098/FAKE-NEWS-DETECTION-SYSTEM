# ============================================================
# SAMPLE CODE 5 — Evaluation Metrics & Cross-Dataset Comparison
# AI XAI 1.0 | Precision, Recall, F1, ROC-AUC, Confusion Matrix
# ============================================================

import pickle
import pandas as pd
import numpy as np
import re
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display needed)
import matplotlib.pyplot as plt

MODEL_PATH = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\sample_code\combined_model.pkl"
LIAR_BASE  = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\liar_dataset\LIAR"
ISOT_BASE  = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\isot_dataset\ISOT"
OUT_DIR    = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\sample_code"

with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

# ─── Load LIAR test split ─────────────────────────────────────
LIAR_COLS = ["id","label","statement","subject","speaker","job_title",
             "state","party","barely_true_ct","false_ct","half_true_ct",
             "mostly_true_ct","pants_fire_ct","context"]
LABEL_MAP = {"true":"REAL","mostly-true":"REAL",
             "half-true":"FAKE","barely-true":"FAKE",
             "false":"FAKE","pants-fire":"FAKE"}

liar_test = pd.read_csv(f"{LIAR_BASE}\\test.tsv", sep="\t",
                         header=None, names=LIAR_COLS, dtype=str)
liar_test["label"] = liar_test["label"].map(LABEL_MAP)
liar_test = liar_test.dropna(subset=["label"])

# ─── Load ISOT test sample (10 % stratified) ─────────────────
def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"^[A-Z\s,]+\(Reuters\)\s*[-–]\s*", "", t)
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"[^\x00-\x7F]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

fake_df = pd.read_csv(f"{ISOT_BASE}\\Fake.csv")[["title","text"]]
true_df = pd.read_csv(f"{ISOT_BASE}\\True.csv")[["title","text"]]
fake_df["label"] = "FAKE"; true_df["label"] = "REAL"
isot = pd.concat([true_df, fake_df], ignore_index=True)
isot["text"] = isot["title"].apply(clean) + " " + isot["text"].apply(clean)

# Stratified 10 % sample — pandas-3.x compatible
fake_samp = isot[isot["label"] == "FAKE"].sample(frac=0.10, random_state=42)
real_samp = isot[isot["label"] == "REAL"].sample(frac=0.10, random_state=42)
isot_test = pd.concat([fake_samp, real_samp]).sample(frac=1, random_state=42).reset_index(drop=True)

# ─── Helper: evaluate on a dataset ───────────────────────────
def evaluate(pipeline, X, y_true, dataset_name):
    y_pred  = pipeline.predict(X)
    y_prob  = pipeline.predict_proba(X)[:, list(pipeline.classes_).index("FAKE")]
    y_bin   = [1 if l == "FAKE" else 0 for l in y_true]

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label="FAKE")
    rec  = recall_score(y_true, y_pred, pos_label="FAKE")
    f1   = f1_score(y_true, y_pred, pos_label="FAKE")
    auc  = roc_auc_score(y_bin, y_prob)

    print(f"\n{'='*50}")
    print(f" {dataset_name}")
    print(f"{'='*50}")
    print(f" Samples   : {len(y_true):,}")
    print(f" Accuracy  : {acc*100:.2f}%")
    print(f" Precision : {prec*100:.2f}%  (FAKE)")
    print(f" Recall    : {rec*100:.2f}%   (FAKE)")
    print(f" F1-Score  : {f1*100:.2f}%   (FAKE)")
    print(f" ROC-AUC   : {auc:.4f}")
    print(f"\n{classification_report(y_true, y_pred)}")

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred, labels=["REAL","FAKE"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["REAL","FAKE"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {dataset_name}")
    safe_name = dataset_name.lower().replace(" ", "_")
    fig.savefig(f"{OUT_DIR}\\cm_{safe_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix saved -> cm_{safe_name}.png")

    return {"dataset": dataset_name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": auc}

# ─── Run evaluations ─────────────────────────────────────────
results = []
results.append(evaluate(pipeline, liar_test["statement"], liar_test["label"],
                         "LIAR Test Split"))
results.append(evaluate(pipeline, isot_test["text"], isot_test["label"],
                         "ISOT Test Sample"))

# ─── Comparison table ─────────────────────────────────────────
print("\n" + "="*60)
print("  CROSS-DATASET COMPARISON SUMMARY")
print("="*60)
comp = pd.DataFrame(results).set_index("dataset")
comp = comp.map(lambda x: f"{x*100:.2f}%" if isinstance(x, float) else x)
print(comp.to_string())
