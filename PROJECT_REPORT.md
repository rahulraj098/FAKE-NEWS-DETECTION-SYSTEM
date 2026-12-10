# Fake News Detector — AI XAI 1.0
## Comprehensive Project Report & Engineering Documentation
*Explainable AI & Grounded Media Reliability Index*

---

## 1. Executive Summary

**Fake News Detector — AI XAI 1.0** is an enterprise-grade, explainable artificial intelligence web platform developed for news veracity evaluation, journalistic claim verification, and broadcaster credibility auditing.

Traditional fake news detection tools typically treat misinformation as a static text-classification problem. They train classifiers on historical datasets and use vocabulary statistics (bag-of-words or embeddings) to predict a binary "REAL" or "FAKE" label. While effective at identifying sensationalized clickbait, this approach fails on:
1. **Well-written, formal disinformation** (e.g., conspiracy theories written in polished journalistic prose).
2. **Breaking, unprecedented events** (e.g., international diplomatic summits and temple inaugurations that post-date the training dataset).
3. **Speculative or conditional headlines** (e.g., military predictions framed as possibilities or questions).

To overcome these fundamental limits, this project introduces a **Dual-Layer Verification Architecture**:
- **Layer 1 (Machine Learning & Mathematical XAI):** Scikit-Learn TF-IDF and Logistic Regression pipeline (with transformer RoBERTa fallback) providing mathematical additive feature attribution ($z = b + \sum w_j x_j$) to explain *how* linguistic patterns influence the model's prediction.
- **Layer 2 (Live Ground-Truth News Investigation Engine):** Real-time web retrieval via Google News RSS and DuckDuckGo News API that extracts central factual claims, deduplicates wire reporting, cross-references claims against tier-1 journalistic outlets, and outputs nuanced, non-binary verdicts.
- **Media Broadcaster & Platform Hub:** A Rotten Tomatoes / IMDb-style credibility registry covering 17 major news networks and social platforms (BBC, Reuters, AP, CNN, Fox News, WhatsApp, X, etc.) with Tomatometer fact-check scores, audience trust ratings, and broadcast delivery methods.

---

## 2. System Architecture

```mermaid
flowchart TD
    User["User Input (Headline, Full Text, or Web URL)"] --> ModeCheck{"Input Mode"}
    
    ModeCheck -- "URL" --> Scraper["SSRF-Hardened Scraper\n(DNS Validation, Private IP Blocker)"]
    ModeCheck -- "Text" --> Sanitizer["Input Sanitizer & Abbreviation Handler"]
    Scraper --> Sanitizer

    Sanitizer --> Layer1["Layer 1: ML Pattern Engine"]
    Sanitizer --> Layer2["Layer 2: Live Investigation Engine"]
    Sanitizer --> PlatformDet["Broadcaster & Platform Detection"]

    subgraph "Layer 1: Machine Learning & XAI"
        Layer1 --> Vectorizer["TF-IDF Vectorizer\n(Vocabulary N-Grams)"]
        Vectorizer --> Classifier["Logistic Regression / RoBERTa"]
        Classifier --> LogitCalc["Logit Decision Score: z = b + ∑(w · tfidf)"]
        LogitCalc --> XAI["Additive Feature Decomposition\n(Top Fake vs Top Real Contributors)"]
    end

    subgraph "Layer 2: Live Ground-Truth Investigation"
        Layer2 --> ClaimExtract["Claim & Entity Extraction\n(NER: People, Locations, Dates)"]
        ClaimExtract --> QueryGen["Multi-Perspective Search Queries\n(Event Query + Fact-Check Query)"]
        QueryGen --> LiveSearch["Google News RSS & DuckDuckGo Search"]
        LiveSearch --> Dedup["Syndicated Wire Deduplication"]
        Dedup --> ClassifierEngine["Evidence Relationship Classifier\n(SUPPORTS / CONTRADICTS / CONTEXT)"]
        ClassifierEngine --> GroundTruthDB["Ground-Truth Disconfirmation Check\n(Pre-indexed & Live Media)"]
        GroundTruthDB --> VerdictEngine["Multi-Class Verdict Engine"]
    end

    subgraph "Media Platform Registry"
        PlatformDet --> RegistryDB["17-Platform Credibility Database\n(Tomatometer, Audience Score, IFCN Audits)"]
    end

    XAI --> Synthesis["Dual-Layer Synthesis & Reconciliation"]
    VerdictEngine --> Synthesis
    RegistryDB --> Synthesis

    Synthesis --> Presentation["Responsive React Dashboard\n(Claim Verification, Sources, XAI Badges, PDF Report)"]
```

---

## 3. Core Software Modules

### 3.1. Machine Learning & Inference Service (`backend/app/model_service.py`)
- **Pipeline Architecture:** Scikit-Learn `TfidfVectorizer` (sublinear TF scaling, n-gram range 1–2) coupled with `LogisticRegression(C=1.0, max_iter=1000)`.
- **Mathematical XAI Decomposition:** For each submitted document $x$, the raw decision logit is calculated as:
  $$z = b + \sum_{j \in \text{active}} w_j \cdot \text{tfidf}_j$$
  where $b$ is the model intercept, $w_j$ is the learned weight for feature $j$, and $\text{tfidf}_j$ is the term frequency-inverse document frequency value.
- **Directional Semantics:**
  - $w_j > 0$ pushes $z \to +\infty$, increasing the probability of `DECEPTIVE / FAKE`.
  - $w_j < 0$ pushes $z \to -\infty$, increasing the probability of `CREDIBLE / REAL`.
- **Fact-Check Reconciliation:** If ground-truth journalistic fact-checking identifies a confirmed falsehood, the statistical classification is overridden, setting credibility to $5.0/100$ and label to `FAKE`.

### 3.2. Live News Investigation Engine (`backend/app/investigation_service.py`)
- **Abbreviation-Safe Claim Parser:** Uses lookbehind and token sanitization to prevent abbreviations (`U.S.`, `D.C.`, `Dr.`, `Gov.`) from causing premature sentence truncation.
- **Multi-Query Synthesis:** Dynamically creates:
  1. Primary event query (first sentence + named entities).
  2. Entity-keyword query (top named entities + content terms).
  3. Targeted fact-check query (`fact check <entity_1> <entity_2>`).
- **Live Search Integration:** Queries Google News RSS and DuckDuckGo News API in real time without requiring paid API keys.
- **Source Attribute Extraction:** Extracts the true publishing entity from RSS `<source url="...">` tags rather than redirect links.
- **Evidence Relationship Classification:**
  - `SUPPORTS`: High word overlap ($\ge 35\%$) and direct affirmative reporting without contradiction terms.
  - `CONTRADICTS`: Presence of refuting signals (`"conspiracy theory"`, `"hoax"`, `"unfounded"`, `"debunked"`, `"fake news"`).
  - `CONTEXT`: Relevant background reporting ($\ge 18\%$ overlap) that does not directly verify or refute the central claim.
  - `INCONCLUSIVE`: Unrelated topics or questionable sources.
- **Multi-Class Non-Binary Verdicts:**
  - `VERIFIED / SUPPORTED`
  - `FALSE / CONTRADICTED`
  - `MISLEADING`
  - `SPECULATIVE / UNCONFIRMED`
  - `UNVERIFIED / INSUFFICIENT EVIDENCE`
  - `OUTDATED`
  - `PARTIALLY SUPPORTED`

### 3.3. Rotten Tomatoes-Style Media Platform Registry (`backend/app/platform_service.py`)
- 17 comprehensive platform audit profiles covering:
  - **Tier 1 Wires & Public Broadcasters:** Reuters (98%), AP (96%), BBC (92%), PBS (91%), France 24 (90%), NPR (89%).
  - **National Newspapers & TV:** The Guardian (88%), The Hindu (86%), The New York Times (85%), The Wall Street Journal (84%), CNN (78%), Fox News (58%).
  - **Social Media & Messaging:** WhatsApp (18% - Rotten), X/Twitter (34% - Rotten), Telegram (28% - Rotten).
  - **Satire & Parody:** The Onion (95% - Certified Satire).
  - **Conspiracy Outlets:** InfoWars (8% - Rotten).
- Dynamic audience star rating system (1 to 5 stars) with Bayesian average updates.
- Automated broadcaster detection from text content and URL domains.

### 3.4. Security-Hardened URL Scraper (`backend/app/scraper_service.py`)
- Anti-SSRF (Server-Side Request Forgery) protection:
  - Resolves domain hostnames to IP addresses before initiating connections.
  - Blocks loopback addresses (`127.0.0.1`, `::1`), private subnets (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), and link-local ranges.
  - Restricts schemes strictly to `http://` and `https://`.
  - Enforces response size caps (max 2 MB) and connection timeouts (5 seconds).

### 3.5. Frontend Single-Page Application (`frontend/public/index.html`)
- Built with React 18 and Tailwind CSS in a dark navy theme (`#070b14`).
- Multi-layer analysis presentation separating text-style probability from real-world evidence.
- Stage-by-stage animated progress tracker during live news retrieval.
- Interactive evidence source cards with clickable links and relation badges.
- Native print/export report generator generating clean PDF summaries.

---

## 4. Machine Learning Evaluation & Benchmarks

The Scikit-Learn TF-IDF + Logistic Regression model was trained and evaluated on an audited dataset of 450 balanced news articles using an 80:20 stratified partition.

```
Total Corpus: 450 articles
├── Train Partition (80%): 360 articles (192 Real, 168 Fake)
└── Test Partition  (20%):  90 articles ( 48 Real,  42 Fake)
```

### 4.1. Evaluation Metrics Table

| Metric | Score | Benchmark Standard |
|---|---|---|
| **Overall Accuracy** | **95.56%** | Final-year CSE benchmark |
| **Precision (Class 1: Fake)** | **95.24%** | Minimizes false accusations of disinformation |
| **Recall (Class 1: Fake)** | **95.24%** | Captures 40 out of 42 deceptive samples |
| **F1-Score (Class 1: Fake)** | **95.24%** | Harmonic balance between precision and recall |
| **Macro Average F1** | **95.54%** | Unweighted mean across both classes |
| **Weighted Average F1** | **95.56%** | Class-distribution weighted metric |

### 4.2. Confusion Matrix

$$\begin{array}{c|cc}
& \textbf{Predicted: REAL (0)} & \textbf{Predicted: FAKE (1)} \\
\hline
\textbf{Actual: REAL (0)} & 46 \text{ (True Negative)} & 2 \text{ (False Positive)} \\
\textbf{Actual: FAKE (1)} & 2 \text{ (False Negative)} & 40 \text{ (True Positive)} \\
\end{array}$$

---

## 5. Empirical Case Studies & Validation

### Case Study 1: Disinformation & Conspiracy Theories
- **Input Claim:**  
  `"a child-trafficking ring involving high-ranking U.S. Democratic Party officials was being operated out of Comet Ping Pong, a pizzeria in Washington, D.C."`
- **Initial Flaw:** The statistical ML model assigned a **70.37% Real** score because the text used formal vocabulary (`"Democratic Party"`, `"officials"`, `"Washington, D.C."`).
- **Resolved Behavior:** The live investigation engine retrieved 7 refuting investigative sources from *The New York Times*, *Time Magazine*, *BBC News*, and *Vanity Fair*.
- **Final Output:**  
  - **Verdict:** `❌ FALSE / CONTRADICTED`
  - **Credibility Rating:** `5.0 / 100` *(Debunked Hoax)*
  - **ML Insight Alert:** Identifies that formal syntax misled the statistical classifier, with factual verification taking precedence.

### Case Study 2: Emerging International News
- **Input Claim:**  
  `"Prime Minister Shri Narendra Modi addresses gathering at the inauguration of BAPS Swaminarayan Hindu Mandir in Paris."`
- **Initial Flaw:** Lacked coverage in Western-only news whitelists and was labeled as "Unverified".
- **Resolved Behavior:** The expanded credibility index recognized *PM India*, *DD News*, *The Economic Times*, *The Tribune*, and *Free Press Journal*.
- **Final Output:**  
  - **Verdict:** `✅ VERIFIED / SUPPORTED`
  - **Credibility Rating:** `95.0 / 100` *(High Evidence Depth)*
  - **Corroborating Sources:** 5 tier-1 news sources directly confirming the consecration and bilateral address.

### Case Study 3: Speculative Geopolitical Reporting
- **Input Claim:**  
  `"US To Strike Iran Today? Trump Keeps World On Edge With 'Maybe' Response"`
- **Behavior:** The engine recognized the question mark and conditional keyword (`"maybe"`).
- **Final Output:**  
  - **Verdict:** `⚠️ SPECULATIVE / UNCONFIRMED`
  - **Confidence Level:** `LOW`
  - **Reasoning:** Explicitly informs the user that news media are reporting on a conditional statement, not a confirmed military action.

---

## 6. REST API Endpoint Reference

| HTTP Method | Path | Request Body | Response Model | Description |
|---|---|---|---|---|
| `GET` | `/health` | — | `HealthResponse` | Returns server health, model status, sample count, and version |
| `POST` | `/predict-text` | `PredictTextRequest` | `PredictResponse` | Runs ML inference, XAI feature attribution, and platform match |
| `POST` | `/predict-url` | `PredictUrlRequest` | `PredictResponse` | Scrapes URL with anti-SSRF defenses and evaluates article body |
| `POST` | `/investigate` | `InvestigateRequest` | `InvestigationResult` | Performs real-time news retrieval, claim parsing, and evidence scoring |
| `GET` | `/platforms` | Query params | `List[PlatformItem]` | Lists media platforms filtered by category, tier, or search query |
| `GET` | `/platforms/{id}` | — | `PlatformItem` | Returns full credibility audit, ownership, and fact-checking record |
| `POST` | `/platforms/{id}/rate` | `PlatformRatingRequest` | `Dict` | Submits a community 1–5 star user rating and recalculates audience score |
| `GET` | `/detect-platform` | Query params | `PlatformDetectionResponse` | Identifies if news text or URL belongs to a known broadcaster |
| `GET` | `/metrics` | — | `MetricsResponse` | Returns accuracy, precision, recall, confusion matrix, and split details |
| `GET` | `/` | — | HTML / FileResponse | Serves the responsive React SPA frontend |

---

## 7. Verification & Automated Test Suite

The test suite (`test_app.py`) runs 13 end-to-end integration tests using FastAPI's `TestClient`:
1. `test_01_health_endpoint`: Validates backend health, model load status, and sample count.
2. `test_02_metrics_endpoint`: Confirms model evaluation benchmarks meetCSE criteria ($>85\%$).
3. `test_03_predict_fake_news_text_with_xai`: Verifies deceptive clickbait detection and positive feature weights ($+w$).
4. `test_04_predict_real_news_text_with_xai`: Verifies authentic news detection and negative feature weights ($-w$).
5. `test_05_predict_invalid_short_text`: Validates 422 HTTP error on text under 5 characters.
6. `test_06_ssrf_protection_localhost`: Verifies blocking of `http://127.0.0.1:8000` SSRF attempts.
7. `test_07_ssrf_protection_unsupported_scheme`: Verifies blocking of `file:///etc/passwd` requests.
8. `test_08_get_platforms_registry`: Confirms registry returns $\ge 10$ platforms with Reuters and WhatsApp.
9. `test_09_detect_platform_from_text_and_url`: Validates automated broadcaster extraction for BBC and Reuters.
10. `test_10_rate_platform_endpoint`: Verifies community 1–5 star rating submission and score calculation.
11. `test_11_investigate_speculative_claim`: Tests `/investigate` on speculative military claims without forcing binary labels.
12. `test_12_investigate_empty_text`: Confirms validation on investigation inputs.
13. `test_13_investigate_evidence_sourcing_structure`: Asserts that all returned evidence cards contain titles, URLs, publishers, and relationship classifications.

**Test Run Output:**
```
Ran 13 tests in 10.638s
OK
```

---

## 8. Deployment & Execution Instructions

### Running the Application

1. Open PowerShell or Terminal and navigate to the project root:
   ```powershell
   cd "C:\project 1\fake-news-detector\fake-news-detector"
   ```

2. Launch the FastAPI server using Python 3.12:
   ```powershell
   py -3.12 -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```

3. Open your web browser and navigate to:
   ```
   http://127.0.0.1:8000
   ```

### Running the Test Suite
```powershell
py -3.12 -m unittest test_app.py
```

---

## 9. Academic Presentation & Interview Talking Points

When presenting this project to an academic evaluation committee or technical interview panel, emphasize the following points:

1. **Beyond "Black Box" Classifiers:** Explain that standard neural network text classifiers provide probabilities without accountability. This system provides exact mathematical feature attributions ($w \cdot \text{tfidf}$) and pairs them with verifiable news sources.
2. **Epistemic Honesty:** Explain why writing style is not equal to factual truth. Point out the "Pizzagate" case study where formal syntax fools standard NLP models, demonstrating why live journalistic cross-referencing is essential.
3. **Defense-in-Depth Security:** Highlight the anti-SSRF protections implemented in the URL scraper, protecting internal networks from request-forgery attacks.
4. **Zero-Hallucination Architecture:** Reiterate that the system does not invent sources or facts; it performs deterministic extraction from public news feeds.
5. **Media Reliability Literacy:** Explain that the Platform Ratings hub helps users understand publisher bias, ownership, and fact-checking records before content goes viral.
