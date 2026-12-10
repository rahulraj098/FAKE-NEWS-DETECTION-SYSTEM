"""
schemas.py - Pydantic Request & Response Data Transfer Objects
Production-grade schemas supporting complete Explainable AI (XAI) feature attribution,
model evaluation breakdowns, security-hardened URL parameters, Rotten Tomatoes-style
media platform credibility ratings, and live news investigation / claim verification.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class PredictTextRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=50000, description="Raw news article text or headline to analyze")

class PredictUrlRequest(BaseModel):
    url: str = Field(..., max_length=2000, description="Web URL of the news article to scrape and analyze")

class XAIContributionItem(BaseModel):
    feature: str
    tfidf_value: float
    coefficient: float
    contribution: float
    direction: str  # "SUPPORTS_FAKE" or "SUPPORTS_REAL"
    abs_contribution: float

class XAIHighlightItem(BaseModel):
    word: str
    weight: float
    sentiment: str  # "deceptive", "credible", "neutral"

class FactCheckResult(BaseModel):
    is_contradiction: bool
    verdict: Optional[str] = None
    evidence: Optional[str] = None
    true_status: Optional[str] = None
    source: Optional[str] = None

class PlatformItem(BaseModel):
    id: str
    name: str
    tagline: str
    category: str
    tomatometer_score: int
    tomatometer_status: str
    audience_score: int
    total_reviews: int
    factual_rating: str
    bias_rating: str
    medium: str
    aired_on: str
    domains: List[str]
    ownership: str
    founded_year: Optional[int] = None
    headquarters: Optional[str] = None
    fact_check_record: str
    critic_consensus: str
    reader_caution: str

class PlatformRatingRequest(BaseModel):
    stars: int = Field(..., ge=1, le=5, description="User rating from 1 to 5 stars")
    review_text: Optional[str] = Field(None, max_length=1000, description="Optional user review commentary")

class PlatformDetectionResponse(BaseModel):
    detected: bool
    matched_by: Optional[str] = None
    matched_value: Optional[str] = None
    platform: Optional[PlatformItem] = None

class PredictResponse(BaseModel):
    label: str  # "REAL" or "FAKE"
    predicted_class: str  # "Likely Real / Credible" or "Likely Fake / Deceptive"
    credibility_score: float  # 0.0 - 100.0 (100 = highly real/credible)
    confidence: float  # 0.0 - 100.0 %
    fake_probability: float  # 0.0 - 1.0
    real_probability: float  # 0.0 - 1.0
    decision_score: float  # raw linear logit z
    intercept: float  # baseline model bias
    word_count: int
    char_count: int
    analysis_timestamp: str
    
    # Explainable AI details
    xai_highlights: List[XAIHighlightItem]
    top_fake_contributors: List[XAIContributionItem]
    top_real_contributors: List[XAIContributionItem]
    total_active_features: int
    
    # Ground-truth fact check
    fact_check: Optional[FactCheckResult] = None
    
    # Metadata for URL scrape
    article_title: Optional[str] = None
    article_author: Optional[str] = None
    published_date: Optional[str] = None
    domain: Optional[str] = None
    url: Optional[str] = None
    
    # Rotten Tomatoes / IMDb Style Platform Association
    detected_platform: Optional[PlatformItem] = None
    
    summary_verdict: str
    ai_disclaimer: str

class PerClassMetric(BaseModel):
    label_id: int
    precision: float
    recall: float
    f1_score: float
    support: int

class AvgMetric(BaseModel):
    precision: float
    recall: float
    f1_score: float

class ConfusionMatrixLabels(BaseModel):
    rows_actual: List[str]
    columns_predicted: List[str]
    tn: int
    fp: int
    fn: int
    tp: int

class MetricsResponse(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    macro_avg: Optional[AvgMetric] = None
    weighted_avg: Optional[AvgMetric] = None
    per_class_metrics: Optional[Dict[str, PerClassMetric]] = None
    total_samples: int
    train_samples: Optional[int] = None
    test_samples: int
    split_ratio: Optional[str] = None
    class_distribution: Optional[Dict[str, Any]] = None
    confusion_matrix: List[List[int]]
    confusion_matrix_labels: Optional[ConfusionMatrixLabels] = None
    model_type: str
    pipeline_stages: Optional[List[str]] = None
    metric_averaging: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    vectorizer_loaded: bool
    sample_count: int
    version: str


# ─────────────────────────────────────────────────────────────────────────────
# LIVE INVESTIGATION & CLAIM VERIFICATION SCHEMAS (Phase 2 Upgrade)
# ─────────────────────────────────────────────────────────────────────────────

class EvidenceSource(BaseModel):
    """A single retrieved and classified news source."""
    title: str
    url: str
    publisher: str
    published_date: Optional[str] = None
    snippet: Optional[str] = None
    domain: Optional[str] = None
    relationship: str  # SUPPORTS | CONTRADICTS | CONTEXT | INCONCLUSIVE
    is_credible: bool
    is_conspiracy: bool
    relevance_explanation: Optional[str] = None


class SourceStats(BaseModel):
    total: int
    supporting: int
    contradicting: int
    contextual: int


class InvestigationResult(BaseModel):
    """Full claim-investigation result from live news retrieval."""
    claim_text: str
    extracted_entities: List[str]
    search_queries_used: List[str]
    retrieval_timestamp: str
    elapsed_seconds: float

    # Verdict
    verdict: str           # e.g. "VERIFIED / SUPPORTED", "FALSE / CONTRADICTED"
    verdict_color: str     # "green" | "red" | "orange" | "gray" | "amber" | "teal"
    verdict_icon: str      # emoji
    confidence_level: str  # "HIGH" | "MEDIUM" | "LOW"
    short_explanation: str

    # Detail
    key_facts: List[str]
    unresolved_questions: List[str]
    reasoning: str
    agrees_with_ml: bool

    # Sources
    sources: List[EvidenceSource]
    source_stats: SourceStats

    # Optional Wikipedia context
    wiki_context: Optional[str] = None


class InvestigateRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=50000,
                      description="The news text or headline to investigate")
    ml_label: Optional[str] = Field("REAL", description="ML model prediction label")
    ml_confidence: Optional[float] = Field(50.0, description="ML model confidence %")
