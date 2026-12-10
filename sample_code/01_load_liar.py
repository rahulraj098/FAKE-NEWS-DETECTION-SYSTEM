# ============================================================
# SAMPLE CODE 1 — Loading and Exploring the LIAR Dataset
# AI XAI 1.0 | Dataset: LIAR (Wang, 2017)
# ============================================================

import pandas as pd

# ----- Column names (LIAR has no header row) ----------------
LIAR_COLUMNS = [
    "id",             # PolitiFact JSON filename
    "label",          # 6-class truthfulness rating
    "statement",      # The political claim text
    "subject",        # Topic tags (comma-separated)
    "speaker",        # Person making the claim
    "job_title",      # Speaker's role
    "state",          # U.S. state
    "party",          # Political party
    "barely_true_ct", # Historical barely-true count
    "false_ct",       # Historical false count
    "half_true_ct",   # Historical half-true count
    "mostly_true_ct", # Historical mostly-true count
    "pants_fire_ct",  # Historical pants-on-fire count
    "context",        # Venue / medium of statement
]

# ----- Load all three splits --------------------------------
BASE = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\liar_dataset\LIAR"

train = pd.read_csv(f"{BASE}\\train.tsv", sep="\t", header=None,
                    names=LIAR_COLUMNS, dtype=str)
valid = pd.read_csv(f"{BASE}\\valid.tsv", sep="\t", header=None,
                    names=LIAR_COLUMNS, dtype=str)
test  = pd.read_csv(f"{BASE}\\test.tsv",  sep="\t", header=None,
                    names=LIAR_COLUMNS, dtype=str)

print("=== LIAR Dataset Splits ===")
print(f"  Train : {len(train):,} rows")
print(f"  Valid : {len(valid):,} rows")
print(f"  Test  : {len(test):,}  rows")
print(f"  Total : {len(train)+len(valid)+len(test):,} rows\n")

# ----- Label distribution -----------------------------------
print("=== Label Distribution (Train) ===")
print(train["label"].value_counts().to_string(), "\n")

# ----- Map 6-class to binary REAL / FAKE --------------------
LABEL_MAP = {
    "true":        "REAL",
    "mostly-true": "REAL",
    "half-true":   "FAKE",   # ambiguous → conservative mapping
    "barely-true": "FAKE",
    "false":       "FAKE",
    "pants-fire":  "FAKE",
}
train["binary_label"] = train["label"].map(LABEL_MAP)
valid["binary_label"] = valid["label"].map(LABEL_MAP)
test["binary_label"]  = test["label"].map(LABEL_MAP)

print("=== Binary Label Distribution (Train) ===")
print(train["binary_label"].value_counts().to_string(), "\n")

# ----- Speaker lie-rate feature -----------------------------
# Convert credit history columns to numeric
credit_cols = ["barely_true_ct","false_ct","half_true_ct",
               "mostly_true_ct","pants_fire_ct"]
for df in [train, valid, test]:
    for col in credit_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

train["total_rulings"]  = train[credit_cols].sum(axis=1)
train["lie_rate"]       = (
    (train["false_ct"] + train["barely_true_ct"] + train["pants_fire_ct"])
    / train["total_rulings"].replace(0, 1)
)

print("=== Speaker Lie-Rate Feature (Train Sample) ===")
print(train[["speaker","label","lie_rate"]].head(10).to_string(index=False))

# ----- Preview -------------------------------------------------
print("\n=== Sample Rows ===")
print(train[["statement","label","speaker","party"]].head(5).to_string(index=False))
