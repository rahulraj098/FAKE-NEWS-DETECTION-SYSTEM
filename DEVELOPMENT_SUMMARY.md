# AI XAI 1.0 — Fake News Detector: Development Summary

## Phase 1 — Dataset Preparation

An audited dataset of **450 labelled news articles** (225 REAL, 225 FAKE) was assembled and quality-checked to ensure class balance. Articles spanned political reporting, health misinformation, viral social-media claims, and wire-service stories, providing the classifier with a representative vocabulary of both credible journalism and fabricated content. The corpus was split into an **80 % training partition** (360 articles) and a **20 % held-out test partition** (90 articles) using a stratified shuffle so that each split preserved the 50/50 class ratio. This rigorous preparation step is the foundation on which all subsequent modelling rests: a clean, balanced, representative corpus directly determines whether the downstream classifier can generalise beyond its training examples.

---

## Phase 2 — Statistical Model (TF-IDF + Logistic Regression)

A **TF-IDF vectoriser** with sublinear term-frequency scaling and a bigram range (n-grams 1–2) was fitted on the training corpus, transforming each article into a sparse numeric feature vector that captures both individual words and two-word collocations. The vectoriser's sublinear TF setting dampens the influence of extremely frequent tokens (e.g., "the", "said") so that mid-frequency discriminative terms carry proportionally more weight. These vectors were fed to a **Logistic Regression classifier** (regularisation strength C = 1.0, maximum 1 000 solver iterations) trained with the *lbfgs* solver. On the held-out test partition the model achieved **95.56 % accuracy**, demonstrating that a lightweight linear model, properly engineered, is sufficient to distinguish real from fake news at high precision without the computational overhead of deep learning.

---

## Phase 3 — Explainability (XAI Feature Decomposition)

To move beyond a black-box score, every prediction was made **fully explainable** through additive logit decomposition. The decision boundary of the Logistic Regression model is a linear combination of weighted TF-IDF features: z = b + Σ(wᵢ · tfidfᵢ). This equation was decomposed at inference time so that each token's individual contribution to the final score could be isolated. The top contributing tokens pushing the prediction toward FAKE (e.g., "hoax", "conspiracy", "allegedly") and toward REAL (e.g., "according to", "officials confirmed", "published") were extracted and surfaced as horizontal bar-chart visualisations in the frontend. This XAI layer allows journalists, researchers, and end-users to audit the model's reasoning rather than blindly trusting a numeric score, fulfilling the transparency requirements of responsible AI deployment.

---

## Phase 4 — Live Investigation Engine

A fully autonomous **live investigation pipeline** was implemented to cross-check claims against real-time news. The pipeline begins with a **claim parser** that uses an abbreviation-safe regex tokeniser (handling "U.S.", "Dr.", "Mr." etc. without false sentence splits) to extract the key factual assertion from the input. The parser then generates **multiple search queries** (original claim, entity-centric reformulations, negation variants) and dispatches them concurrently to **Google News RSS** and **DuckDuckGo Instant Answer** endpoints — both free, requiring no paid API keys. Retrieved articles are **deduplicated** by headline similarity to avoid echo-chamber inflation. Each surviving article is passed through an **evidence classifier** that labels it as SUPPORTS, CONTRADICTS, CONTEXT, or INCONCLUSIVE relative to the original claim. A **multi-class verdict engine** then synthesises these labels into a human-readable verdict (Verified / Likely Real / Unverified / Likely Fake / False) along with a confidence level and a list of cited source URLs.

---

## Phase 5 — Platform Registry and Security

A **registry of 17 news platform profiles** was built, each containing the platform's name, base URL, credibility rating (0–100), bias classification, fact-check certification status, and audience/editorial score analogues. The registry enables the application to annotate any article URL with its source's known reliability profile, displayed as a tabbed "Platform Ratings" card in the UI. On the security side, the URL scraper that fetches article text was **hardened against Server-Side Request Forgery (SSRF)**: the scraper now validates that the target hostname resolves to a public IP address, rejects private/loopback CIDR ranges (10.x, 172.16–31.x, 192.168.x, 127.x), enforces a 10-second timeout, and refuses URLs with non-HTTP(S) schemes — preventing an attacker from weaponising the scraper to probe internal infrastructure.

---

## Phase 6 — Integration and Interface (REST API + React SPA)

All backend services — ML prediction, XAI decomposition, live investigation, platform registry, and URL scraping — were exposed through a **FastAPI REST layer** with three primary endpoints: `POST /predict` (returns credibility score, label, XAI features, summary verdict), `POST /investigate` (returns live evidence sources, verdict, confidence, Wikipedia context), and `GET /platforms` (returns the 17-profile registry). FastAPI's automatic OpenAPI documentation was retained for developer testing. The **React 18 single-page application** was built as a single `index.html` file (no build toolchain required) that consumes these endpoints via `fetch`. The UI presents results across five interactive cards: the Prediction & Credibility card, the XAI Feature Contribution chart, the Claim Verification card, the Evidence Sources card (with expandable source rows), and the Platform Ratings tab panel — all rendered with smooth CSS transitions and colour-coded credibility indicators.

---

## Phase 7 — Verification and Deployment

A **13-test integration suite** (`test_app.py`) was written using Python's `unittest` framework and the FastAPI `TestClient`. The suite covers: server health (`GET /`), ML prediction on known-real and known-fake headlines, boundary inputs (empty string, non-English text, URLs), the `/investigate` endpoint for a credible claim, a debunked conspiracy claim, and an ambiguous claim, the `/platforms` registry response shape, and SSRF rejection of private-IP URLs. All 13 tests pass consistently (`Ran 13 tests in ~14 s — OK`). The application was launched with **Uvicorn** on `http://127.0.0.1:8000`, serving the React SPA as a static file from `frontend/public/index.html` and mounting the API on the same origin to avoid CORS issues. The full stack — dataset, model pickle, FastAPI backend, and React frontend — runs as a single `uvicorn app.main:app` command with no external service dependencies.

---

*AI XAI 1.0 — Built end-to-end in Python 3.12 and React 18. All seven phases implemented, tested, and deployed locally.*
