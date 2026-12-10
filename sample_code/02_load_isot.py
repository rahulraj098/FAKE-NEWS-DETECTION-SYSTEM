# ============================================================
# SAMPLE CODE 2 — Loading and Exploring the ISOT Dataset
# AI XAI 1.0 | Dataset: ISOT (Ahmed et al., 2018)
# ============================================================

import pandas as pd
import re

BASE = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\isot_dataset\ISOT"

# ----- Load both files and attach labels --------------------
fake = pd.read_csv(f"{BASE}\\Fake.csv")
true = pd.read_csv(f"{BASE}\\True.csv")

fake["label"] = "FAKE"
true["label"] = "REAL"

# ----- Combine into single DataFrame -----------------------
df = pd.concat([true, fake], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print("=== ISOT Dataset Overview ===")
print(f"  Total rows : {len(df):,}")
print(f"  Columns    : {list(df.columns)}")
print(f"  REAL       : {(df['label']=='REAL').sum():,}")
print(f"  FAKE       : {(df['label']=='FAKE').sum():,}\n")

# ----- Subject distribution ---------------------------------
print("=== Subject Distribution ===")
print(df.groupby(["label","subject"]).size().reset_index(name="count")
        .sort_values("count", ascending=False).to_string(index=False), "\n")

# ----- Text cleaning function --------------------------------
def clean_text(text: str) -> str:
    """Remove Reuters boilerplate, URLs, special characters."""
    if not isinstance(text, str):
        return ""
    # Remove Reuters location prefix e.g. "WASHINGTON (Reuters) - "
    text = re.sub(r"^[A-Z\s,]+\(Reuters\)\s*[-–]\s*", "", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove special/non-ASCII characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"]  = df["text"].apply(clean_text)
df["clean_title"] = df["title"].apply(clean_text)

# ----- Word count features ----------------------------------
df["title_word_count"] = df["clean_title"].apply(lambda x: len(x.split()))
df["text_word_count"]  = df["clean_text"].apply(lambda x: len(x.split()))

print("=== Avg Word Count by Label ===")
print(df.groupby("label")[["title_word_count","text_word_count"]]
        .mean().round(1).to_string(), "\n")

# ----- Full text = title + body (for richer TF-IDF) --------
df["full_text"] = df["clean_title"] + " " + df["clean_text"]

print("=== Sample Cleaned Rows ===")
print(df[["label","clean_title","subject"]].head(5).to_string(index=False))
