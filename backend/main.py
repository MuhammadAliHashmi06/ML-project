import logging
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


PROJECT_DIR = Path(__file__).resolve().parents[1]
MAX_BATCH_ROWS = 5000
MAX_REVIEW_LENGTH = 20000
DEFAULT_FRONTEND_ORIGIN = "http://localhost:3000,http://127.0.0.1:3000"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = FastAPI(title="Amazon Review Intelligence API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "FRONTEND_ORIGIN", DEFAULT_FRONTEND_ORIGIN
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ReviewRequest(BaseModel):
    review: str = Field(min_length=1, max_length=MAX_REVIEW_LENGTH)


class BatchRequest(BaseModel):
    reviews: list[Annotated[str, Field(max_length=MAX_REVIEW_LENGTH)]] = Field(
        min_length=1,
        max_length=MAX_BATCH_ROWS,
    )


class InsightRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    batch_summary: dict[str, Any] | None = None


@lru_cache(maxsize=1)
def get_analyzer():
    from review_analyzer import ReviewAnalyzer

    return ReviewAnalyzer()


def _blank_review_result(review: str) -> dict[str, Any]:
    return {
        "review": review,
        "sentiment": "Uncertain",
        "confidence": 0.0,
        "positive_probability": None,
        "negative_probability": None,
        "explanation": [],
        "aspects": [],
        "warning": "The review is empty and was not analyzed.",
    }


def summarize_batch(results: list[dict[str, Any]]) -> dict[str, Any]:
    sentiment_counts = Counter(result["sentiment"] for result in results)
    aspect_counts: dict[str, Counter[str]] = {}

    for result in results:
        for aspect in result["aspects"]:
            counts = aspect_counts.setdefault(aspect["aspect"], Counter())
            counts[aspect["sentiment"]] += 1

    confidences = [
        result["confidence"]
        for result in results
        if result.get("confidence") is not None
    ]
    return {
        "scope": "Current uploaded batch",
        "review_count": len(results),
        "overall_sentiment": dict(sentiment_counts),
        "mean_overall_confidence": (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        ),
        "aspects": {
            name: {
                "mentions": sum(counts.values()),
                "positive": counts["Positive"],
                "negative": counts["Negative"],
                "uncertain": counts["Uncertain"],
            }
            for name, counts in sorted(
                aspect_counts.items(),
                key=lambda item: (-sum(item[1].values()), item[0]),
            )
        },
    }


def _load_analyzer():
    try:
        return get_analyzer()
    except Exception as exc:
        logger.exception("Could not load the saved review-analysis artifacts.")
        raise HTTPException(
            status_code=503,
            detail="Review analysis is unavailable because the saved ML artifacts could not be loaded.",
        ) from exc


@app.get("/api/health")
def health() -> dict[str, str]:
    try:
        get_analyzer()
    except Exception:
        logger.exception("Health check could not load ML artifacts.")
        return {"status": "unavailable"}
    return {"status": "ok"}


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    summary_path = (
        PROJECT_DIR / "ML_Models" / "evaluation" / "llm_knowledge_summary.json"
    )
    try:
        import json

        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.exception("Could not load the saved dashboard summary.")
        raise HTTPException(
            status_code=503,
            detail="Dashboard evaluation data is unavailable.",
        ) from exc

    reliability = summary.get("final_test_model_reliability")
    aspects = summary.get("aspects")
    scope = summary.get("analysis_scope")
    if not isinstance(reliability, dict) or not isinstance(aspects, dict):
        raise HTTPException(
            status_code=503,
            detail="Dashboard evaluation data has an unexpected format.",
        )
    return {
        "model": reliability,
        "analysis_scope": scope if isinstance(scope, dict) else {},
        "aspects": [
            {"aspect": name, **values}
            for name, values in sorted(
                aspects.items(),
                key=lambda item: (-int(item[1].get("mentions", 0)), item[0]),
            )
            if isinstance(values, dict)
        ],
        "limitations": summary.get("limitations", []),
    }


@app.post("/api/analyze")
def analyze(request: ReviewRequest) -> dict[str, Any]:
    if not request.review.strip():
        raise HTTPException(status_code=422, detail="Please enter a customer review.")
    analyzer = _load_analyzer()
    try:
        return analyzer.analyze(request.review)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Review analysis failed.")
        raise HTTPException(status_code=500, detail="Review analysis failed.") from exc


@app.post("/api/analyze/batch")
def analyze_batch(request: BatchRequest) -> dict[str, Any]:
    if any(not isinstance(review, str) for review in request.reviews):
        raise HTTPException(status_code=422, detail="Every review must be text.")

    analyzer = _load_analyzer()
    results = []
    try:
        for review in request.reviews:
            results.append(
                analyzer.analyze(review) if review.strip() else _blank_review_result(review)
            )
    except Exception as exc:
        logger.exception("Batch review analysis failed.")
        raise HTTPException(status_code=500, detail="Batch review analysis failed.") from exc

    return {"results": results, "summary": summarize_batch(results)}


@app.post("/api/insights")
def insights(request: InsightRequest) -> dict[str, str]:
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Please enter a question.")

    try:
        from gemini_llm import ask_review_question_with_status

        answer, status = ask_review_question_with_status(
            request.question,
            request.batch_summary,
        )
    except Exception as exc:
        logger.exception("Gemini insights request failed.")
        raise HTTPException(
            status_code=502,
            detail="Gemini insights are temporarily unavailable.",
        ) from exc

    if status != "success":
        status_code = 503 if status == "missing_key" else 502
        raise HTTPException(status_code=status_code, detail=answer)
    return {"answer": answer}
