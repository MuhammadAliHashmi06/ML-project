import html
import re

import joblib
import numpy as np
import os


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

ASPECT_MAPPING = {
    "Battery": [
        "battery life", "battery", "charge", "charging", "charger",
        "power reserve",
    ],
    "Screen/Display": [
        "screen", "display", "screen quality", "touchscreen",
        "resolution", "bright screen",
    ],
    "Camera": [
        "camera", "photos", "photo quality", "picture", "pictures",
        "image quality", "video quality",
    ],
    "Audio/Sound": [
        "sound", "sound quality", "audio", "speaker", "speakers",
        "headphone", "microphone",
    ],
    "Performance": [
        "performance", "speed", "fast", "slow", "responsive",
        "smooth", "lag", "processor",
    ],
    "Quality": [
        "quality", "build quality", "construction", "material",
        "materials",
    ],
    "Price/Value": [
        "price", "cost", "value", "worth", "cheap", "expensive",
        "money",
    ],
    "Durability": [
        "durable", "durability", "broke", "broken", "sturdy",
        "long lasting",
    ],
    "Design": [
        "design", "look", "looks", "appearance", "style", "color",
    ],
    "Size/Weight": [
        "size", "small", "large", "weight", "lightweight", "bulky",
        "portable",
    ],
    "Delivery/Shipping": [
        "delivery", "shipping", "shipping speed", "arrival",
        "arrived", "package arrived",
    ],
    "Packaging": [
        "packaging", "package", "box", "sealed",
    ],
    "Ease of Use": [
        "easy to use", "easy", "simple", "setup", "installation",
        "user friendly", "instructions",
    ],
    "Customer Service": [
        "customer service", "support", "seller", "warranty",
        "return", "refund",
    ],
    "Storage/Memory": [
        "storage", "memory", "hard drive", "disk", "space",
        "capacity",
    ],
    "Connectivity": [
        "wifi", "wi-fi", "bluetooth", "connection", "connectivity",
        "usb", "network",
    ],
}

POSITIVE_CUES = {
    "excellent", "great", "awesome", "amazing", "perfect", "perfectly",
    "good", "love", "best", "works", "working", "fast", "easy",
    "smooth", "durable", "sturdy", "clear", "bright", "recommend",
    "impressed", "satisfied", "comfortable", "beautiful", "strong",
}

NEGATIVE_CUES = {
    "terrible", "awful", "bad", "poor", "worst", "broke", "broken",
    "disappointing", "disappointed", "slow", "failed", "failure",
    "horrible", "cheap", "waste", "useless", "uncomfortable", "difficult",
    "problem", "issues", "return", "refund", "drains", "leaks",
}


def clean_text(value):
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = CONTROL_RE.sub(" ", text)
    text = text.lower()
    return WHITESPACE_RE.sub(" ", text).strip()


def load_aspect_artifacts():
    vectorizer = joblib.load(VECTORIZER_PATH)
    if os.path.exists(CALIBRATED_PATH):
        artifact = joblib.load(CALIBRATED_PATH)
        model = artifact["base_model"]
        calibrator = artifact["calibrator"]
    else:
        model = joblib.load(MODEL_PATH)
        calibrator = None
    return model, vectorizer, calibrator


MODEL, VECTORIZER, CALIBRATOR = load_aspect_artifacts()


def calibrate_positive_probability(raw_positive):
    if CALIBRATOR is None:
        return float(raw_positive)
    epsilon = 1e-7
    clipped = np.clip(raw_positive, epsilon, 1.0 - epsilon)
    logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return float(CALIBRATOR.predict_proba(logit)[0, 1])


def overall_sentiment(review_text):
    matrix = VECTORIZER.transform([clean_text(review_text)])
    positive_index = int(np.flatnonzero(MODEL.classes_ == 1)[0])
    raw_positive = float(MODEL.predict_proba(matrix)[0, positive_index])
    positive = calibrate_positive_probability(raw_positive)
    negative = 1.0 - positive
    confidence = max(positive, negative)
    if confidence < 0.55:
        sentiment = "Uncertain"
    else:
        sentiment = "Positive" if positive >= 0.5 else "Negative"
    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "positive_probability": positive,
        "negative_probability": negative,
    }


def extract_aspects(review_text):
    cleaned = clean_text(review_text)
    matches = []
    for canonical, aliases in ASPECT_MAPPING.items():
        for alias in aliases:
            pattern = re.compile(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])")
            for match in pattern.finditer(cleaned):
                matches.append(
                    {
                        "canonical": canonical,
                        "alias": alias,
                        "start": match.start(),
                        "end": match.end(),
                        "text": match.group(0),
                    }
                )
    matches.sort(key=lambda item: (item["start"], -len(item["text"])))

    selected = []
    occupied = set()
    for match in matches:
        span = set(range(match["start"], match["end"]))
        if span.isdisjoint(occupied):
            selected.append(match)
            occupied.update(span)
    selected.sort(key=lambda item: item["start"])
    return selected


def context_window(cleaned, start, end, word_radius=10):
    boundaries = list(re.finditer(
        r"[,.!?;]|\b(?:but|however|although|yet|except)\b",
        cleaned,
    ))
    segment_start = 0
    for boundary in boundaries:
        segment_end = boundary.start()
        if segment_start <= start <= segment_end:
            segment = cleaned[segment_start:segment_end].strip()
            if len(segment.split()) >= 2:
                return segment
        if boundary.start() >= start:
            break
        segment_start = boundary.end()
    if segment_start <= start:
        segment = cleaned[segment_start:].strip()
        if segment:
            return segment

    words = cleaned.split()
    character_positions = []
    offset = 0
    for word in words:
        character_positions.append((offset, offset + len(word)))
        offset += len(word) + 1

    mention_index = None
    for index, (word_start, word_end) in enumerate(character_positions):
        if word_start <= start < word_end or word_start < end <= word_end:
            mention_index = index
            break
    if mention_index is None:
        return cleaned
    begin = max(0, mention_index - word_radius)
    finish = min(len(words), mention_index + word_radius + 1)
    return " ".join(words[begin:finish])


def aspect_sentiment(review_text, aspect_match):
    cleaned = clean_text(review_text)
    context = context_window(
        cleaned,
        aspect_match["start"],
        aspect_match["end"],
    )
    words = set(re.findall(r"[a-z]+(?:'[a-z]+)?", context))
    positive_cues = words.intersection(POSITIVE_CUES)
    negative_cues = words.intersection(NEGATIVE_CUES)

    matrix = VECTORIZER.transform([context])
    positive_index = int(np.flatnonzero(MODEL.classes_ == 1)[0])
    raw_positive = float(MODEL.predict_proba(matrix)[0, positive_index])
    positive = calibrate_positive_probability(raw_positive)
    negative = 1.0 - positive
    confidence = max(positive, negative)

    if confidence < 0.60 or (
        len(positive_cues) == 0
        and len(negative_cues) == 0
        and len(context.split()) < 4
    ):
        sentiment = "Uncertain"
    else:
        sentiment = "Positive" if positive >= 0.5 else "Negative"

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "positive_probability": positive,
        "negative_probability": negative,
        "context": context,
    }


def analyze_review(review_text):
    cleaned = clean_text(review_text)
    overall = overall_sentiment(cleaned)
    matches = extract_aspects(cleaned)
    aspects = []
    seen = set()
    for match in matches:
        canonical = match["canonical"]
        if canonical in seen:
            continue
        seen.add(canonical)
        details = aspect_sentiment(cleaned, match)
        aspects.append(
            {
                "aspect": canonical,
                "sentiment": details["sentiment"],
                "confidence": details["confidence"],
                "positive_probability": details["positive_probability"],
                "negative_probability": details["negative_probability"],
                "context": details["context"],
            }
        )
    return {
        "review": review_text,
        "overall": overall,
        "aspects": aspects,
    }
