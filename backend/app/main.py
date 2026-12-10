"""
main.py - FastAPI Application & REST Endpoints
Production-grade AI REST service for fake news detection, URL scraping with SSRF protection,
genuine Explainable AI (XAI) feature attribution, evaluation dashboard, and Rotten Tomatoes /
IMDb-style media platform credibility registry.
"""

import os
import sys

# Ensure backend directory is in sys.path regardless of execution working directory
BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from typing import Optional, List
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from app.schemas import (
    PredictTextRequest,
    PredictUrlRequest,
    PredictResponse,
    MetricsResponse,
    HealthResponse,
    PlatformItem,
    PlatformRatingRequest,
    PlatformDetectionResponse,
    InvestigateRequest,
    InvestigationResult,
    EvidenceSource,
    SourceStats,
)
from app.model_service import model_service
from app.scraper_service import extract_article_from_url
from app.platform_service import platform_service
from app.investigation_service import investigate_claim

app = FastAPI(
    title="Fake News Detector — AI XAI 1.0",
    description="Explainable AI for News Credibility Analysis using TF-IDF / RoBERTa, real-time event verification, and Rotten Tomatoes-style Media Platform Reliability Ratings.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend", "public")

# Ensure frontend public folder exists
os.makedirs(FRONTEND_DIR, exist_ok=True)

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Health check endpoint to verify backend state and ML model load status."""
    sample_count = (
        model_service.metrics.get("total_samples", 450)
        if model_service.metrics else 450
    )
    return HealthResponse(
        status="OK",
        model_loaded=model_service.model is not None,
        vectorizer_loaded=model_service.vectorizer is not None,
        sample_count=sample_count,
        version="1.0.0"
    )

@app.post("/predict-text", response_model=PredictResponse, tags=["Prediction"])
def predict_text(request: PredictTextRequest):
    """
    Analyzes raw input news text for credibility, probability, confidence, XAI feature attributions,
    and identifies the platform/broadcaster where the news is aired or sourced.
    """
    cleaned = request.text.strip()
    if len(cleaned) < 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input text must be at least 5 characters long."
        )
    
    try:
        res = model_service.predict(cleaned)
        
        # Detect if news text mentions a known platform / broadcaster
        platform_match = platform_service.detect_platform_from_text_or_url(text=cleaned)
        detected_p = platform_match["platform"] if platform_match else None

        return PredictResponse(
            label=res["label"],
            predicted_class=res["predicted_class"],
            credibility_score=res["credibility_score"],
            confidence=res["confidence"],
            fake_probability=res["fake_probability"],
            real_probability=res["real_probability"],
            decision_score=res["decision_score"],
            intercept=res.get("intercept", 0.0),
            word_count=res["word_count"],
            char_count=res["char_count"],
            analysis_timestamp=res["analysis_timestamp"],
            xai_highlights=res["xai_highlights"],
            top_fake_contributors=res["top_fake_contributors"],
            top_real_contributors=res["top_real_contributors"],
            total_active_features=res["total_active_features"],
            fact_check=res["fact_check"],
            detected_platform=detected_p,
            summary_verdict=res["summary_verdict"],
            ai_disclaimer=res["ai_disclaimer"]
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/predict-url", response_model=PredictResponse, tags=["Prediction"])
def predict_url(request: PredictUrlRequest):
    """
    Scrapes a web article from the given URL with SSRF protection and analyzes body text,
    metadata, and looks up the platform's Rotten Tomatoes / IMDb-style reliability rating.
    """
    cleaned_url = request.url.strip() if request.url else ""
    if not cleaned_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide a valid URL."
        )

    try:
        article_data = extract_article_from_url(cleaned_url)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(err)
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"URL scraping error: {str(err)}"
        )

    try:
        res = model_service.predict(article_data["text"])
        
        # Detect platform from URL and text
        platform_match = platform_service.detect_platform_from_text_or_url(
            text=article_data["text"],
            url=article_data["url"]
        )
        detected_p = platform_match["platform"] if platform_match else None

        return PredictResponse(
            label=res["label"],
            predicted_class=res["predicted_class"],
            credibility_score=res["credibility_score"],
            confidence=res["confidence"],
            fake_probability=res["fake_probability"],
            real_probability=res["real_probability"],
            decision_score=res["decision_score"],
            intercept=res.get("intercept", 0.0),
            word_count=res["word_count"],
            char_count=res["char_count"],
            analysis_timestamp=res["analysis_timestamp"],
            xai_highlights=res["xai_highlights"],
            top_fake_contributors=res["top_fake_contributors"],
            top_real_contributors=res["top_real_contributors"],
            total_active_features=res["total_active_features"],
            fact_check=res["fact_check"],
            article_title=article_data["title"],
            article_author=article_data["author"],
            published_date=article_data.get("published_date"),
            domain=article_data["domain"],
            url=article_data["url"],
            detected_platform=detected_p,
            summary_verdict=res["summary_verdict"],
            ai_disclaimer=res["ai_disclaimer"]
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error on scraped text: {str(e)}"
        )

# ==========================================
# Rotten Tomatoes / IMDb Style Platform Hub Endpoints
# ==========================================

@app.get("/platforms", response_model=List[PlatformItem], tags=["Platform Ratings"])
def get_platforms(
    category: Optional[str] = Query(None, description="Category filter (e.g. 'Broadcasters & TV', 'Wire & Print', 'Social Media & Messaging')"),
    min_score: Optional[int] = Query(None, description="Minimum Tomatometer credibility score"),
    query: Optional[str] = Query(None, description="Search term for platform name or keywords")
):
    """
    Returns media platforms, broadcasters, and channels with their Rotten Tomatoes-style
    credibility ratings, audience trust scores, and factual reporting audits.
    """
    return platform_service.get_all_platforms(category=category, min_score=min_score, query=query)

@app.get("/platforms/{platform_id}", response_model=PlatformItem, tags=["Platform Ratings"])
def get_platform_details(platform_id: str):
    """Returns detailed credibility audit and audience rating breakdown for a specific platform."""
    platform = platform_service.get_platform_by_id(platform_id)
    if not platform:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Platform '{platform_id}' not found in registry."
        )
    return platform

@app.post("/platforms/{platform_id}/rate", tags=["Platform Ratings"])
def rate_platform(platform_id: str, request: PlatformRatingRequest):
    """
    Submits a community user rating (1 to 5 stars) for a news broadcaster or platform,
    updating its Audience Score in the active session.
    """
    try:
        return platform_service.add_user_rating(
            platform_id=platform_id,
            stars=request.stars,
            review_text=request.review_text
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

@app.get("/detect-platform", response_model=PlatformDetectionResponse, tags=["Platform Ratings"])
def detect_platform(query: Optional[str] = None, url: Optional[str] = None):
    """Identifies if a news snippet or web domain belongs to a known broadcaster/platform."""
    match = platform_service.detect_platform_from_text_or_url(text=query, url=url)
    if match:
        return PlatformDetectionResponse(
            detected=True,
            matched_by=match["matched_by"],
            matched_value=match["matched_value"],
            platform=match["platform"]
        )
    return PlatformDetectionResponse(detected=False)

@app.get("/metrics", response_model=MetricsResponse, tags=["Evaluation"])
def get_metrics():
    """Returns comprehensive model evaluation metrics, per-class report, and confusion matrix."""
    return model_service.get_metrics()


@app.post("/investigate", response_model=InvestigationResult, tags=["Investigation"])
def investigate_news(request: InvestigateRequest):
    """
    Live claim investigation endpoint.
    Extracts the central claim, retrieves real-time news from Google News RSS and
    DuckDuckGo News, classifies each source's relationship to the claim (SUPPORTS /
    CONTRADICTS / CONTEXT / INCONCLUSIVE), and returns a structured verdict with
    evidence cards and AI reasoning.

    Does NOT fabricate sources or results — all evidence is retrieved live.
    """
    cleaned = request.text.strip()
    if len(cleaned) < 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input text must be at least 5 characters."
        )

    try:
        raw = investigate_claim(
            text=cleaned,
            ml_label=request.ml_label or "REAL",
            ml_confidence=request.ml_confidence or 50.0,
        )

        # Convert raw sources list to EvidenceSource objects
        evidence_sources = [
            EvidenceSource(
                title=s.get("title", ""),
                url=s.get("url", ""),
                publisher=s.get("publisher", ""),
                published_date=s.get("published_date"),
                snippet=s.get("snippet"),
                domain=s.get("domain"),
                relationship=s.get("relationship", "INCONCLUSIVE"),
                is_credible=s.get("is_credible", False),
                is_conspiracy=s.get("is_conspiracy", False),
                relevance_explanation=s.get("relevance_explanation"),
            )
            for s in raw.get("sources", [])
        ]

        stats = raw.get("source_stats", {"total": 0, "supporting": 0, "contradicting": 0, "contextual": 0})

        return InvestigationResult(
            claim_text=raw["claim_text"],
            extracted_entities=raw.get("extracted_entities", []),
            search_queries_used=raw.get("search_queries_used", []),
            retrieval_timestamp=raw["retrieval_timestamp"],
            elapsed_seconds=raw.get("elapsed_seconds", 0.0),
            verdict=raw["verdict"],
            verdict_color=raw["verdict_color"],
            verdict_icon=raw["verdict_icon"],
            confidence_level=raw["confidence_level"],
            short_explanation=raw["short_explanation"],
            key_facts=raw.get("key_facts", []),
            unresolved_questions=raw.get("unresolved_questions", []),
            reasoning=raw["reasoning"],
            agrees_with_ml=raw.get("agrees_with_ml", True),
            sources=evidence_sources,
            source_stats=SourceStats(**stats),
            wiki_context=raw.get("wiki_context"),
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Investigation error: {str(e)}"
        )

# Serve static frontend SPA
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/", include_in_schema=False)
def serve_index():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse({
        "message": "Fake News Detector API is running.",
        "docs_url": "/docs",
        "health_check": "/health"
    })
