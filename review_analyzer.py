from typing import Any, Dict, List

from aspect_sentiment import (
    analyze_review,
    load_aspect_artifacts,
)
from stage8_confidence_explainability import clean_text, explain_prediction


class ReviewAnalyzer:
    def __init__(self) -> None:
        self.model, self.vectorizer, self.calibrator = load_aspect_artifacts()

    def analyze(self, review_text: str) -> Dict[str, Any]:
        if not isinstance(review_text, str) or not review_text.strip():
            raise ValueError("Please enter a customer review.")

        cleaned = clean_text(review_text)
        if len(cleaned.split()) < 2:
            return {
                "review": review_text,
                "sentiment": "Uncertain",
                "confidence": 0.0,
                "positive_probability": None,
                "negative_probability": None,
                "explanation": [
                    {
                        "feature": "Review too short",
                        "direction": "Uncertain",
                        "contribution": 0.0,
                    }
                ],
                "aspects": [],
                "warning": "The review is too short for reliable analysis.",
            }

        aspect_analysis = analyze_review(cleaned)
        overall = aspect_analysis["overall"]
        explanation = explain_prediction(
            cleaned,
            self.model,
            self.vectorizer,
            self.calibrator,
        )

        explanation_rows: List[Dict[str, Any]] = []
        for feature, contribution in explanation["Top Positive Contributions"]:
            explanation_rows.append(
                {
                    "feature": feature,
                    "direction": "Positive",
                    "contribution": float(contribution),
                }
            )
        for feature, contribution in explanation["Top Negative Contributions"]:
            explanation_rows.append(
                {
                    "feature": feature,
                    "direction": "Negative",
                    "contribution": float(contribution),
                }
            )

        return {
            "review": review_text,
            "sentiment": overall["sentiment"],
            "confidence": float(overall["confidence"]),
            "positive_probability": float(overall["positive_probability"]),
            "negative_probability": float(overall["negative_probability"]),
            "explanation": explanation_rows,
            "aspects": [
                {
                    "aspect": aspect["aspect"],
                    "sentiment": aspect["sentiment"],
                    "confidence": float(aspect["confidence"]),
                    "context": aspect["context"],
                }
                for aspect in aspect_analysis["aspects"]
            ],
        }

    def analyze_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.analyze(text) for text in texts]
