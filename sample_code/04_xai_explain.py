# ============================================================
# SAMPLE CODE 4 — XAI: Explainable Feature Decomposition
# AI XAI 1.0 | Logit decomposition into per-token contributions
# ============================================================

import pickle
import numpy as np

MODEL_PATH = r"C:\Users\rahul\.gemini\antigravity\brain\43494b53-0f4b-447f-bc8c-09895b0bae1c\scratch\sample_code\combined_model.pkl"

with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

vectorizer = pipeline.named_steps["tfidf"]
clf        = pipeline.named_steps["clf"]

# Class order: pipeline.classes_ → ['FAKE', 'REAL'] (alphabetical)
# clf.coef_[0] = weights for class index 0
# We want FAKE vs REAL: positive weight → pushes toward FAKE
classes   = list(clf.classes_)           # e.g. ['FAKE', 'REAL']
fake_idx  = classes.index("FAKE")
real_idx  = classes.index("REAL")

# Feature names from TF-IDF vocabulary
feature_names = vectorizer.get_feature_names_out()

def explain_prediction(text: str, top_n: int = 10):
    """
    Decompose the logistic regression decision into additive
    per-feature contributions.

    Decision rule:
        z = bias + sum(weight_i * tfidf_i)
    Positive z  → FAKE
    Negative z  → REAL
    """
    # Transform text to TF-IDF vector
    tfidf_vec = vectorizer.transform([text])          # sparse (1, V)

    # Get weights for the FAKE class
    weights = clf.coef_[fake_idx]                     # shape (V,)

    # Per-feature contribution = weight * tfidf value
    contributions = np.array(tfidf_vec.todense()).flatten() * weights

    # Bias term
    bias = clf.intercept_[fake_idx]

    # Final logit score
    logit = bias + contributions.sum()

    # Probability via sigmoid
    prob_fake = 1 / (1 + np.exp(-logit))
    label     = "FAKE" if prob_fake > 0.5 else "REAL"
    credibility = round((1 - prob_fake) * 100, 2)

    # Top tokens pushing toward FAKE (positive contribution)
    top_fake_idx = contributions.argsort()[::-1][:top_n]
    top_fake     = [(feature_names[i], round(contributions[i], 4))
                    for i in top_fake_idx if contributions[i] > 0]

    # Top tokens pushing toward REAL (negative contribution)
    top_real_idx = contributions.argsort()[:top_n]
    top_real     = [(feature_names[i], round(-contributions[i], 4))
                    for i in top_real_idx if contributions[i] < 0]

    return {
        "label":         label,
        "prob_fake":     round(prob_fake * 100, 2),
        "credibility":   credibility,
        "logit":         round(logit, 4),
        "bias":          round(bias, 4),
        "top_fake_tokens": top_fake,
        "top_real_tokens": top_real,
    }


# ─── Demo ────────────────────────────────────────────────────
samples = [
    "Scientists confirm COVID-19 vaccines are safe and effective.",
    "Government secretly using 5G towers to control the population.",
    "President signs new infrastructure bill into law.",
    "Hillary Clinton runs a child trafficking ring from a pizza shop.",
]

for text in samples:
    result = explain_prediction(text)
    print("-" * 60)
    print(f"TEXT       : {text[:70]}")
    print(f"PREDICTION : {result['label']}  |  "
          f"Credibility: {result['credibility']}%  |  "
          f"P(FAKE): {result['prob_fake']}%")
    print(f"LOGIT      : z = {result['bias']} (bias) + features = {result['logit']}")
    print(f"TOP FAKE TOKENS : {result['top_fake_tokens'][:5]}")
    print(f"TOP REAL TOKENS : {result['top_real_tokens'][:5]}")
    print()
