import html
import os
import re

import joblib
import numpy as np


PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
MODEL_PATH = os.path.join(
    PROJECT_DIR, "ML_Models", "saved_models", "best_logistic_regression.pkl"
)
CALIBRATED_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Models",
    "saved_models",
    "calibrated_logistic_regression.pkl",
)
VECTORIZER_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Feature_Engineering",
    "models",
    "tfidf_vectorizer.pkl",
)

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value):
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = CONTROL_RE.sub(" ", text)
    text = text.lower()
    return WHITESPACE_RE.sub(" ", text).strip()


def load_artifacts():
    if os.path.exists(CALIBRATED_PATH):
        artifact = joblib.load(CALIBRATED_PATH)
        return (
            artifact["base_model"],
            artifact["vectorizer"],
            artifact["calibrator"],
        )
    return (
        joblib.load(MODEL_PATH),
        joblib.load(VECTORIZER_PATH),
        None,
    )


MODEL, VECTORIZER, CALIBRATOR = load_artifacts()


def explain_prediction(review_text):
    cleaned = clean_text(review_text)
    matrix = VECTORIZER.transform([cleaned])
    positive_index = int(np.flatnonzero(MODEL.classes_ == 1)[0])
    raw_positive = float(MODEL.predict_proba(matrix)[0, positive_index])

    if CALIBRATOR is None:
        positive = raw_positive
    else:
        epsilon = 1e-7
        clipped = np.clip(raw_positive, epsilon, 1.0 - epsilon)
        logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        positive = float(CALIBRATOR.predict_proba(logit)[0, 1])

    negative = 1.0 - positive
    prediction = "Positive" if positive >= 0.5 else "Negative"
    confidence = max(positive, negative)

    coefficients = MODEL.coef_[0]
    feature_names = np.asarray(VECTORIZER.get_feature_names_out())
    local = {}
    row = matrix.tocoo()
    for feature_index, value in zip(row.col, row.data):
        contribution = float(value * coefficients[feature_index])
        if contribution != 0:
            local[str(feature_names[feature_index])] = contribution

    positive_contributions = sorted(
        ((name, value) for name, value in local.items() if value > 0),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    negative_contributions = sorted(
        ((name, abs(value)) for name, value in local.items() if value < 0),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    return {
        "Prediction": prediction,
        "Confidence": confidence,
        "Positive Probability": positive,
        "Negative Probability": negative,
        "Top Positive Contributions": positive_contributions,
        "Top Negative Contributions": negative_contributions,
    }


def main():
    reviews = [
        "The battery life is excellent and the phone works perfectly.",
        "The screen broke after two days and the product is terrible.",
        "The product is okay, but the battery could be better.",
        "The battery lasts all day but the screen is terrible.",
    ]
    for review in reviews:
        result = explain_prediction(review)
        print(f"\nReview:\n{review}")
        print(f"Prediction: {result['Prediction']}")
        print(f"Confidence: {result['Confidence']:.2%}")
        print(f"Positive probability: {result['Positive Probability']:.2%}")
        print(f"Negative probability: {result['Negative Probability']:.2%}")
        print("Top positive contributing features:")
        print(
            ", ".join(name for name, _ in result["Top Positive Contributions"])
            or "None"
        )
        print("Top negative contributing features:")
        print(
            ", ".join(name for name, _ in result["Top Negative Contributions"])
            or "None"
        )


if __name__ == "__main__":
    main()
