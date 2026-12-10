# 📊 Dataset Analysis Report
## AI XAI 1.0 — Fake News Detector
### LIAR Dataset + ISOT Dataset — Comprehensive Study

---

## Executive Summary

Two benchmark datasets were used to train, validate, and contextualise the AI XAI 1.0 Fake News Detector system. The **LIAR dataset** provides fine-grained, politically attributed, short-form claim annotations across six truthfulness categories; the **ISOT Fake News Dataset** provides large-scale, full-article binary labels drawn from Reuters (real) and politically partisan web sources (fake). Together they span **57,790 labelled records**, covering U.S. politics, world news, health, economics, and social media misinformation from 2015 to 2018.

---

## 1. Dataset Overview

| Property | LIAR | ISOT |
|---|---|---|
| **Source** | PolitiFact.com fact-checking | University of Victoria (UVic) |
| **Format** | TSV (3 splits) | CSV (2 files) |
| **Total Records** | **12,836** | **44,954** |
| **Label Type** | 6-class fine-grained | Binary (REAL / FAKE) |
| **Content Type** | Short political statements (~18 words) | Full news articles (~400–600 words) |
| **Speaker Metadata** | ✅ Yes (name, party, state, job) | ❌ No |
| **Credit History** | ✅ Yes (5 rolling counts) | ❌ No |
| **Date Range** | 2007 – 2017 | April 2016 – September 2017 |
| **Domain** | U.S. political fact-checking | U.S. & World politics / news |

---

## 2. LIAR Dataset — Detailed Analysis

### 2.1 Structure and Schema

The LIAR dataset, introduced by Wang (2017) in *"Liar, Liar Pants on Fire"*, is distributed as three TSV files with **14 columns** per record:

| Col | Field | Description |
|-----|-------|-------------|
| 0 | `id` | PolitiFact JSON filename (e.g. `2635.json`) |
| 1 | `label` | Truthfulness rating (6 classes) |
| 2 | `statement` | The claim text |
| 3 | `subject` | Topic tags (comma-separated) |
| 4 | `speaker` | Person/organisation making the claim |
| 5 | `job_title` | Speaker's role at time of statement |
| 6 | `state` | U.S. state affiliation |
| 7 | `party` | Political party |
| 8 | `barely_true_count` | Historical count of "barely true" rulings |
| 9 | `false_count` | Historical count of "false" rulings |
| 10 | `half_true_count` | Historical count of "half true" rulings |
| 11 | `mostly_true_count` | Historical count of "mostly true" rulings |
| 12 | `pants_fire_count` | Historical count of "pants on fire" rulings |
| 13 | `context` | Venue/medium of statement |

### 2.2 Dataset Splits

| Split | Records | % of Total |
|-------|---------|------------|
| **Train** | 10,269 | 80.0 % |
| **Validation** | 1,284 | 10.0 % |
| **Test** | 1,283 | 10.0 % |
| **Total** | **12,836** | 100 % |

### 2.3 Label Distribution

LIAR uses a **6-class ordinal scale** from most false to most true:

| Label | Train | Valid | Test | Total | % |
|-------|-------|-------|------|-------|---|
| `half-true` | 2,123 | 248 | 267 | 2,638 | 20.6 % |
| `false` | 1,998 | 263 | 250 | 2,511 | 19.6 % |
| `mostly-true` | 1,966 | 251 | 249 | 2,466 | 19.2 % |
| `true` | 1,683 | 169 | 211 | 2,063 | 16.1 % |
| `barely-true` | 1,657 | 237 | 214 | 2,108 | 16.4 % |
| `pants-fire` | 842 | 116 | 92 | 1,050 | 8.2 % |
| **Total** | **10,269** | **1,284** | **1,283** | **12,836** | 100 % |

> [!NOTE]
> The dataset is **near-balanced** across the middle four labels but has fewer `pants-fire` (blatantly false) and more `half-true` records. For binary classification tasks, `true` + `mostly-true` are typically mapped to REAL (38.3 %), while `false` + `barely-true` + `pants-fire` + `half-true` are mapped to FAKE (61.7 %) — creating a mild class imbalance.

### 2.4 Speaker Analysis

**Total unique speakers in train set: 3,341**

Top 10 most-cited speakers:

| Rank | Speaker | Statements |
|------|---------|-----------|
| 1 | Barack Obama | 493 |
| 2 | Donald Trump | 274 |
| 3 | Hillary Clinton | 239 |
| 4 | Mitt Romney | 180 |
| 5 | Scott Walker | 150 |
| 6 | John McCain | 148 |
| 7 | Rick Perry | 142 |
| 8 | Chain Email | 142 |
| 9 | Marco Rubio | 117 |
| 10 | Rick Scott | 115 |

> [!NOTE]
> "Chain Email" appearing as a top speaker highlights that viral misinformation forwarded via email is explicitly tracked as a source category in LIAR.

### 2.5 Party Distribution (Train)

| Party | Count | % |
|-------|-------|---|
| Republican | 4,510 | 43.9 % |
| Democrat | 3,345 | 32.6 % |
| None / Independent | 1,895 | 18.5 % |
| Organization | 220 | 2.1 % |
| Other (libertarian, activist, journalist…) | 299 | 2.9 % |

> [!IMPORTANT]
> Republicans account for ~44 % of all statements. This political skew is a known limitation of LIAR and must be considered when interpreting model bias — the classifier may learn party-associated language patterns, not just truthfulness signals.

### 2.6 Top Subject Categories (Train)

| Rank | Subject | Mentions |
|------|---------|---------|
| 1 | Economy | 1,165 |
| 2 | Health Care | 1,134 |
| 3 | Taxes | 996 |
| 4 | Federal Budget | 749 |
| 5 | Education | 731 |
| 6 | Jobs | 713 |
| 7 | State Budget | 698 |
| 8 | Candidates' Biography | 654 |
| 9 | Elections | 608 |
| 10 | Immigration | 534 |
| 11 | Foreign Policy | 471 |
| 12 | Crime | 448 |
| 13 | History | 406 |
| 14 | Energy | 383 |
| 15 | Legal Issues | 345 |

### 2.7 Geographic Distribution — Top U.S. States (Train)

| State | Count |
|-------|-------|
| (National / None) | 2,208 |
| Texas | 1,009 |
| Florida | 1,001 |
| Wisconsin | 716 |
| New York | 658 |
| Illinois | 562 |
| Ohio | 449 |
| Georgia | 427 |
| Virginia | 409 |
| Rhode Island | 372 |

### 2.8 Statement Length

- **Average word count per statement:** ~17.9 words
- **Nature:** Short, clipped political assertions (not full articles)
- **Examples:** *"Says the Annies List political group supports third-trimester abortions on demand."*

### 2.9 Credit History Feature

Each speaker carries a **rolling historical count** of past PolitiFact rulings (5 credit history columns). This unique metadata allows models to incorporate a speaker's lying track record as a feature — a capability absent from most fake news datasets.

| Barack Obama credit history (sample) | barely-true: 70 | false: 71 | half-true: 160 | mostly-true: 163 | pants-fire: 9 |

---

## 3. ISOT Dataset — Detailed Analysis

### 3.1 Structure and Schema

The ISOT Fake News Dataset, compiled by Ahmed et al. at the University of Victoria, consists of two CSV files with **4 columns** each:

| Col | Field | Description |
|-----|-------|-------------|
| 0 | `title` | Article headline |
| 1 | `text` | Full article body text |
| 2 | `subject` | Topic category |
| 3 | `date` | Publication date |

### 3.2 Dataset Composition

| File | Label | Records | Size |
|------|-------|---------|------|
| `True.csv` | REAL | 21,417 | 51.1 MB |
| `Fake.csv` | FAKE | 23,537 | 59.9 MB |
| **Combined** | — | **44,954** | **111.0 MB** |

**Class balance:** 47.6 % REAL vs. 52.4 % FAKE — near-balanced binary dataset.

### 3.3 Subject Distribution

**Real news subjects (True.csv):**

| Subject | Count | % |
|---------|-------|---|
| politicsNews | 11,272 | 52.6 % |
| worldnews | 10,145 | 47.4 % |

**Fake news subjects (Fake.csv):**

| Subject | Count | % |
|---------|-------|---|
| News | 9,050 | 38.4 % |
| politics | 6,841 | 29.1 % |
| left-news | 4,459 | 18.9 % |
| Government News | 1,570 | 6.7 % |
| US_News | 783 | 3.3 % |
| Middle-east | 778 | 3.3 % |
| Other | 56 | 0.2 % |

> [!NOTE]
> True articles come **exclusively** from Reuters (politicsNews + worldnews). Fake articles originate from partisan or conspiracy websites. This sourcing strategy creates a detectable stylistic bias — models may learn publisher style rather than factual content, inflating accuracy metrics.

### 3.4 Temporal Coverage

| File | Earliest Date | Latest Date |
|------|--------------|-------------|
| Fake.csv | February 14, 2018 | September 9, 2017 |
| True.csv | April 1, 2016 | September 9, 2017 |

> [!NOTE]
> Both datasets predominantly cover the **U.S. 2016 Presidential Election cycle** through the first year of the Trump presidency — a politically charged period with high fake news prevalence.

### 3.5 Content Characteristics

**Title length:**
| | Avg Words in Title |
|--|--|
| Fake articles | **14.8 words** |
| True articles | **10.0 words** |

> [!TIP]
> Fake news titles are significantly **longer and more sensational** on average (+48 % word count). This is a strong stylistic signal — fake headlines tend to be hyperbolic and detailed while real Reuters headlines are terse and factual. This single feature alone carries high discriminative power.

**Article text length:**

| | Avg Words in Text Body |
|--|--|
| Fake articles | **423.5 words** |
| True articles | **386.6 words** |

- Fake articles run **~9.5 % longer** than true articles on average
- Both files total **~111 MB** of raw text, making this a **large-scale NLP dataset**

---

## 4. Comparative Analysis — LIAR vs. ISOT

| Dimension | LIAR | ISOT | Winner for ML |
|-----------|------|------|---------------|
| **Scale** | 12,836 records | 44,954 records | ISOT ✅ |
| **Class balance** | Moderate (6-class imbalance) | Near-perfect (47:53) | ISOT ✅ |
| **Content richness** | Short claims (~18 words) | Full articles (~450 words) | ISOT ✅ |
| **Label granularity** | 6-class ordinal | Binary | LIAR ✅ |
| **Speaker metadata** | ✅ Rich (party, state, history) | ❌ None | LIAR ✅ |
| **Temporal span** | 10 years (2007–2017) | 18 months (2016–2017) | LIAR ✅ |
| **Subject diversity** | 15+ categories | 2 real + 6 fake | LIAR ✅ |
| **Source diversity** | 3,341 speakers | 1 real source (Reuters) | LIAR ✅ |
| **Bias risk** | Political speaker bias | Publisher/style bias | LIAR ✅ |
| **Real-world applicability** | High (claims = social media style) | Medium (articles = structured) | LIAR ✅ |
| **Training speed** | Fast (short text) | Slower (long text) | LIAR ✅ |
| **XAI interpretability** | High (word-level features on short claims) | Medium (diluted by long text) | LIAR ✅ |

---

## 5. Known Limitations and Biases

### 5.1 LIAR Limitations
1. **Political domain only** — All statements come from U.S. political figures via PolitiFact. The model trained on LIAR may not generalise to health misinformation, scientific denial, or non-English fake news.
2. **Republican overrepresentation** — 44 % Republican vs. 33 % Democrat. A classifier may learn party-correlated language as a proxy for truthfulness.
3. **Temporal lag** — Statements from pre-2016 may reference outdated political contexts.
4. **Short text** — At ~18 words/statement, there is limited linguistic signal per example vs. full articles.
5. **Annotator subjectivity** — PolitiFact ratings are assigned by human editors; inter-rater reliability is not published.

### 5.2 ISOT Limitations
1. **Source homogeneity in REAL class** — All real articles are from Reuters. The model may learn "Reuters writing style" as the REAL signal rather than factual accuracy.
2. **Narrow time window** — 2016–2017 only; fake news styles and topics evolve rapidly.
3. **No speaker attribution** — Cannot incorporate source credibility signals.
4. **Subject imbalance** — Real = politics + world only; Fake = broader (left-news, government, Middle-east). The classifier may use subject as a shortcut.
5. **Binary labels only** — Cannot model nuance (half-true, misleading, satire).

---

## 6. Application to AI XAI 1.0

### 6.1 Current System (450-article dataset)
The AI XAI 1.0 system was initially trained on a **450-article internal dataset** balanced 50/50 across REAL/FAKE, achieving **95.56 % test accuracy**. This high accuracy was partly due to the small, internally consistent dataset.

### 6.2 Recommended Upgrade Path

| Phase | Action | Expected Impact |
|-------|--------|----------------|
| **Phase A** | Retrain on ISOT (44,954 articles) | Higher generalisation; handle full-length news articles |
| **Phase B** | Fine-tune or augment with LIAR (12,836 claims) | Better short-form claim handling; speaker-aware features |
| **Phase C** | Multi-label output using LIAR's 6-class scale | Richer verdicts (not just REAL/FAKE) |
| **Phase D** | Ensemble: ISOT model + LIAR model + existing model | Best of all three for coverage |

### 6.3 Mapping LIAR Labels to System Verdicts

| LIAR Label | System Verdict | Credibility Range |
|------------|---------------|------------------|
| `true` | ✅ Verified | 80–100 |
| `mostly-true` | 🟢 Likely Real | 65–79 |
| `half-true` | 🟡 Unverified | 45–64 |
| `barely-true` | 🟠 Likely Fake | 25–44 |
| `false` | 🔴 False | 10–24 |
| `pants-fire` | 🔴 False (Override) | 0–9 |

### 6.4 Feature Engineering Opportunities

From LIAR's metadata, the following features can significantly boost model performance:
- **Credit history ratio:** `false_count / (sum of all counts)` — speaker's historical lie rate
- **Party encoding:** one-hot or embedding for political affiliation
- **State encoding:** geographic region as political proxy
- **Job seniority:** President > Senator > State Rep (ordinal encoding)

From ISOT's structure:
- **Title-to-text ratio:** emotional loading in headline vs. body
- **Title length:** longer titles correlate with fake
- **Reuters byline detection:** presence of "(Reuters)" as credibility signal

---

## 7. Statistical Summary Table

| Metric | LIAR | ISOT | Combined |
|--------|------|------|---------|
| Total records | 12,836 | 44,954 | **57,790** |
| Total FAKE records | ~7,817 (false+barely+pants+½ht) | 23,537 | ~31,354 |
| Total REAL records | ~5,019 | 21,417 | ~26,436 |
| Unique sources/speakers | 3,341 speakers | 1 (Reuters) + ~50 fake sites | — |
| Avg content length | 17.9 words | ~450 words | — |
| Label classes | 6 | 2 | — |
| Date range | 2007 – 2017 | 2016 – 2018 | 2007 – 2018 |
| Language | English | English | English |
| Metadata richness | ★★★★★ | ★★☆☆☆ | — |
| Scale | ★★☆☆☆ | ★★★★★ | — |
| XAI suitability | ★★★★★ | ★★★☆☆ | — |

---

## 8. Conclusion

Both datasets are **complementary and non-redundant**:

- **LIAR** is the gold standard for fine-grained, speaker-attributed political claim verification with rich metadata — ideal for the short-form claim-parsing pipeline in AI XAI 1.0's Layer 2 (Live Investigation).
- **ISOT** is the gold standard for full-article binary classification at scale — ideal for retraining AI XAI 1.0's Layer 1 (Statistical ML model) to handle complete news articles rather than headlines.

The **combined corpus of 57,790 labelled records** spanning 11 years (2007–2018), 3,341+ speakers, 15+ subject categories, and two fundamentally different content types provides the AI XAI 1.0 system with a robust empirical foundation that is broadly representative of real-world misinformation.

> [!IMPORTANT]
> For the next version of AI XAI 1.0, retraining the TF-IDF + Logistic Regression model on the combined LIAR + ISOT corpus (with ISOT's binary labels and LIAR's ordinal labels mapped to a 3-class scheme: REAL / UNCERTAIN / FAKE) is strongly recommended to improve real-world generalisation beyond the current 450-article training set.

---

*Report generated: October 26, 2026 | AI XAI 1.0 — Dataset Analysis Division*
*LIAR source: Wang (2017), ACL. ISOT source: Ahmed et al. (2018), UVic.*
