import gc
import html
import os
import random
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
VALIDATION_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "validation.parquet")
MODEL_PATH = os.path.join(
    PROJECT_DIR, "ML_Models", "saved_models", "best_logistic_regression.pkl"
)
VECTORIZER_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Feature_Engineering",
    "models",
    "tfidf_vectorizer.pkl",
)
MODEL_DIR = os.path.join(PROJECT_DIR, "ML_Models", "saved_models")
EVALUATION_DIR = os.path.join(PROJECT_DIR, "ML_Models", "evaluation")
REPORT_DIR = os.path.join(PROJECT_DIR, "ML_Models", "reports")

RANDOM_STATE = 42
CHUNK_SIZE = 100_000
CALIBRATION_SIZE = 100_000
HELDOUT_SIZE = 300_000
N_BINS = 10
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value):
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = CONTROL_RE.sub(" ", text)
    text = text.lower()
    return WHITESPACE_RE.sub(" ", text).strip()


def positive_probability(model, matrix):
    probabilities = model.predict_proba(matrix)
    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return probabilities[:, positive_index]


def stratified_reservoir_indices(path, targets):
    rng = random.Random(RANDOM_STATE)
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    parquet = pq.ParquetFile(path)
    offset = 0

    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["label"],
        use_threads=True,
    ):
        labels = batch.to_pandas()["label"].to_numpy(dtype=np.int64)
        for local_offset, label in enumerate(labels):
            if label not in seen:
                raise RuntimeError(f"Unexpected validation label: {label}")
            seen[label] += 1
            target = targets[label]
            global_offset = offset + local_offset
            if len(reservoirs[label]) < target:
                reservoirs[label].append(global_offset)
            else:
                slot = rng.randint(1, seen[label])
                if slot <= target:
                    reservoirs[label][rng.randrange(target)] = global_offset
        offset += len(labels)

    if offset != parquet.metadata.num_rows:
        raise RuntimeError("Validation row count changed while scanning.")
    return reservoirs, seen


def collect_calibration_and_heldout(path, calibration_indices, heldout_targets):
    calibration_set = set(calibration_indices)
    rng = random.Random(RANDOM_STATE + 1)
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    calibration_text = {0: [], 1: []}
    calibration_label = {0: [], 1: []}
    parquet = pq.ParquetFile(path)
    offset = 0

    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["review_body", "label"],
        use_threads=True,
    ):
        frame = batch.to_pandas()
        for local_offset, (review, label) in enumerate(
            zip(frame["review_body"], frame["label"])
        ):
            label = int(label)
            if label not in seen:
                raise RuntimeError(f"Unexpected validation label: {label}")
            global_offset = offset + local_offset
            cleaned = clean_text(review)
            if global_offset in calibration_set:
                calibration_text[label].append(cleaned)
                calibration_label[label].append(label)
                continue

            seen[label] += 1
            target = heldout_targets[label]
            if len(reservoirs[label]) < target:
                reservoirs[label].append(cleaned)
            else:
                slot = rng.randint(1, seen[label])
                if slot <= target:
                    reservoirs[label][rng.randrange(target)] = cleaned
        offset += len(frame)
        del frame
        gc.collect()

    heldout_text = reservoirs[0] + reservoirs[1]
    heldout_labels = np.concatenate(
        [
            np.zeros(len(reservoirs[0]), dtype=np.int8),
            np.ones(len(reservoirs[1]), dtype=np.int8),
        ]
    )

    cal_text = calibration_text[0] + calibration_text[1]
    cal_labels = np.concatenate(
        [
            np.zeros(len(calibration_text[0]), dtype=np.int8),
            np.ones(len(calibration_text[1]), dtype=np.int8),
        ]
    )

    order = random.Random(RANDOM_STATE + 2)
    cal_order = list(range(len(cal_text)))
    order.shuffle(cal_order)
    cal_text = [cal_text[index] for index in cal_order]
    cal_labels = cal_labels[cal_order]

    heldout_order = list(range(len(heldout_text)))
    order = random.Random(RANDOM_STATE + 3)
    order.shuffle(heldout_order)
    heldout_text = [heldout_text[index] for index in heldout_order]
    heldout_labels = heldout_labels[heldout_order]

    return cal_text, cal_labels, heldout_text, heldout_labels


def reliability_curve(y_true, probabilities, n_bins=N_BINS):
    bin_ids = np.minimum((probabilities * n_bins).astype(np.int64), n_bins - 1)
    rows = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        if count:
            rows.append(
                {
                    "Bin": bin_id + 1,
                    "Bin_Range": f"[{bin_id / n_bins:.1f}, {(bin_id + 1) / n_bins:.1f})",
                    "Mean_Predicted_Probability": float(probabilities[mask].mean()),
                    "Observed_Positive_Frequency": float(y_true[mask].mean()),
                    "Sample_Count": count,
                }
            )
        else:
            rows.append(
                {
                    "Bin": bin_id + 1,
                    "Bin_Range": f"[{bin_id / n_bins:.1f}, {(bin_id + 1) / n_bins:.1f})",
                    "Mean_Predicted_Probability": np.nan,
                    "Observed_Positive_Frequency": np.nan,
                    "Sample_Count": 0,
                }
            )
    return pd.DataFrame(rows)


def extract_feature_tables(model, vectorizer):
    coefficients = model.coef_[0].astype(np.float64)
    feature_names = np.asarray(vectorizer.get_feature_names_out())

    positive_count = 50
    positive_indices = np.argsort(coefficients)[-positive_count:][::-1]
    negative_indices = np.argsort(coefficients)[:positive_count]

    positive = pd.DataFrame(
        {
            "feature": feature_names[positive_indices],
            "coefficient": coefficients[positive_indices],
        }
    )
    negative = pd.DataFrame(
        {
            "feature": feature_names[negative_indices],
            "coefficient": coefficients[negative_indices],
        }
    )
    combined = pd.concat(
        [
            positive.assign(Sentiment="Positive"),
            negative.assign(Sentiment="Negative"),
        ],
        ignore_index=True,
    )
    combined = combined[
        ["feature", "coefficient", "Sentiment"]
    ].rename(
        columns={
            "feature": "Feature",
            "coefficient": "Coefficient",
        }
    )
    return positive.rename(
        columns={"feature": "Feature", "coefficient": "Coefficient"}
    ), negative.rename(
        columns={"feature": "Feature", "coefficient": "Coefficient"}
    ), combined


def write_feature_plot(combined):
    plot_data = pd.concat(
        [
            combined[combined["Sentiment"] == "Positive"].nlargest(20, "Coefficient"),
            combined[combined["Sentiment"] == "Negative"].nsmallest(20, "Coefficient"),
        ]
    )
    plot_data = plot_data.sort_values("Coefficient")

    colors = np.where(plot_data["Coefficient"] >= 0, "#2ca02c", "#d62728")
    fig, axis = plt.subplots(figsize=(9, 10))
    axis.barh(plot_data["Feature"], plot_data["Coefficient"], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title("Strongest Logistic Regression Sentiment Features")
    axis.set_xlabel("Coefficient (positive = Positive; negative = Negative)")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(EVALUATION_DIR, "top_sentiment_features.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)


def explain_prediction(review_text, model, vectorizer, calibrator=None):
    cleaned = clean_text(review_text)
    matrix = vectorizer.transform([cleaned])
    raw_positive = float(positive_probability(model, matrix)[0])
    if calibrator is None:
        positive = raw_positive
    else:
        epsilon = 1e-7
        clipped = np.clip(raw_positive, epsilon, 1.0 - epsilon)
        logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        positive = float(calibrator.predict_proba(logit)[0, 1])

    negative = 1.0 - positive
    prediction = "Positive" if positive >= 0.5 else "Negative"
    confidence = max(positive, negative)

    coefficients = model.coef_[0]
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    row = matrix.tocoo()
    local = {}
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


def write_low_confidence_report():
    path = os.path.join(EVALUATION_DIR, "low_confidence_reviews.csv")
    frame = pd.read_csv(path)
    lengths = frame["review_body"].fillna("").astype(str).str.split().str.len()
    text = frame["review_body"].fillna("").astype(str)
    mixed_markers = re.compile(
        r"\b(?:but|however|although|yet|except|while|on the other hand)\b",
        re.IGNORECASE,
    )
    weak_markers = re.compile(
        r"\b(?:okay|average|maybe|possibly|not sure|not bad|could be better)\b",
        re.IGNORECASE,
    )

    mixed_count = int(text.str.contains(mixed_markers, regex=True).sum())
    weak_count = int(text.str.contains(weak_markers, regex=True).sum())
    short_count = int((lengths <= 20).sum())

    report = [
        "LOW-CONFIDENCE TEST-SAMPLE DESCRIPTIVE ANALYSIS",
        "",
        f"Saved sample size: {len(frame):,}",
        f"Mean review length: {lengths.mean():.2f} words",
        f"Median review length: {lengths.median():.2f} words",
        f"Short reviews (20 words or fewer): {short_count:,}",
        f"Reviews containing mixed/contradictory markers "
        f"(but, however, although, yet, while, except): {mixed_count:,}",
        f"Reviews containing weak or tentative language "
        f"(okay, average, maybe, possibly, not sure, not bad): {weak_count:,}",
        "",
        "Interpretation:",
        "- This report describes only the already saved low-confidence test sample.",
        "- It does not establish causation and does not use the test set for retraining.",
        "- Low-confidence cases may contain mixed or weak sentiment language.",
        "- Counts above indicate that these patterns are present, not that they caused uncertainty.",
    ]
    with open(
        os.path.join(REPORT_DIR, "Low_Confidence_Error_Analysis.txt"),
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write("\n".join(report))


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EVALUATION_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    if model.classes_.tolist() != [0, 1]:
        raise RuntimeError(f"Unexpected model classes: {model.classes_.tolist()}")
    if len(vectorizer.vocabulary_) != 100_000:
        raise RuntimeError("Unexpected TF-IDF vocabulary size.")

    validation_rows = pq.ParquetFile(VALIDATION_PATH).metadata.num_rows
    print(f"Validation rows: {validation_rows:,}", flush=True)

    parquet = pq.ParquetFile(VALIDATION_PATH)
    label_counts = {0: 0, 1: 0}
    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["label"],
        use_threads=True,
    ):
        counts = batch.to_pandas()["label"].value_counts()
        label_counts[0] += int(counts.get(0, 0))
        label_counts[1] += int(counts.get(1, 0))

    calibration_targets = {
        label: int(round(CALIBRATION_SIZE * label_counts[label] / validation_rows))
        for label in (0, 1)
    }
    calibration_targets[1] = CALIBRATION_SIZE - calibration_targets[0]
    calibration_indices, _ = stratified_reservoir_indices(
        VALIDATION_PATH, calibration_targets
    )
    calibration_offsets = calibration_indices[0] + calibration_indices[1]

    heldout_targets = {
        label: int(round(HELDOUT_SIZE * label_counts[label] / validation_rows))
        for label in (0, 1)
    }
    heldout_targets[1] = HELDOUT_SIZE - heldout_targets[0]

    (
        calibration_text,
        calibration_labels,
        heldout_text,
        heldout_labels,
    ) = collect_calibration_and_heldout(
        VALIDATION_PATH,
        calibration_offsets,
        heldout_targets,
    )

    if len(calibration_text) != CALIBRATION_SIZE:
        raise RuntimeError(
            f"Calibration subset size mismatch: {len(calibration_text):,}"
        )
    if len(heldout_text) != HELDOUT_SIZE:
        raise RuntimeError(
            f"Heldout subset size mismatch: {len(heldout_text):,}"
        )

    calibration_matrix = vectorizer.transform(calibration_text)
    calibration_raw = positive_probability(model, calibration_matrix)
    del calibration_text, calibration_matrix
    gc.collect()

    epsilon = 1e-7
    clipped_calibration = np.clip(calibration_raw, epsilon, 1.0 - epsilon)
    calibration_logit = np.log(
        clipped_calibration / (1.0 - clipped_calibration)
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        solver="lbfgs",
        C=1e6,
        random_state=RANDOM_STATE,
        max_iter=100,
    )
    calibrator.fit(calibration_logit, calibration_labels)

    heldout_matrix = vectorizer.transform(heldout_text)
    heldout_raw = positive_probability(model, heldout_matrix)
    del heldout_text, heldout_matrix
    gc.collect()

    heldout_clipped = np.clip(heldout_raw, epsilon, 1.0 - epsilon)
    heldout_logit = np.log(
        heldout_clipped / (1.0 - heldout_clipped)
    ).reshape(-1, 1)
    heldout_calibrated = calibrator.predict_proba(heldout_logit)[:, 1]

    raw_brier = brier_score_loss(heldout_labels, heldout_raw)
    raw_log_loss = log_loss(heldout_labels, heldout_raw, labels=[0, 1])
    calibrated_brier = brier_score_loss(
        heldout_labels, heldout_calibrated
    )
    calibrated_log_loss = log_loss(
        heldout_labels, heldout_calibrated, labels=[0, 1]
    )

    reliability = reliability_curve(heldout_labels, heldout_raw)
    reliability.to_csv(
        os.path.join(EVALUATION_DIR, "calibration_curve_validation.csv"),
        index=False,
    )
    fig, axis = plt.subplots(figsize=(7, 6))
    valid = reliability["Sample_Count"] > 0
    axis.plot(
        reliability.loc[valid, "Mean_Predicted_Probability"],
        reliability.loc[valid, "Observed_Positive_Frequency"],
        marker="o",
        linewidth=2,
        label="Raw Logistic Regression",
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Predicted Probability")
    axis.set_ylabel("Observed Positive Frequency")
    axis.set_title("Validation Reliability Curve (Positive Class)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(EVALUATION_DIR, "calibration_curve_validation.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    comparison = pd.DataFrame(
        [
            {
                "Model": "Raw Logistic Regression",
                "Brier_Score": raw_brier,
                "Log_Loss": raw_log_loss,
            },
            {
                "Model": "Calibrated Logistic Regression",
                "Brier_Score": calibrated_brier,
                "Log_Loss": calibrated_log_loss,
            },
        ]
    )
    comparison.to_csv(
        os.path.join(EVALUATION_DIR, "calibration_comparison.csv"),
        index=False,
    )

    meaningful_improvement = (
        calibrated_brier < raw_brier - 1e-5
        and calibrated_log_loss < raw_log_loss - 1e-5
    )
    calibration_metadata = pd.DataFrame(
        [
            {
                "calibration_method": "Platt sigmoid on logit of positive probability",
                "calibration_data_source": "validation.parquet",
                "calibration_sample_size": CALIBRATION_SIZE,
                "random_seed": RANDOM_STATE,
                "calibration_negative_rows": int(np.sum(calibration_labels == 0)),
                "calibration_positive_rows": int(np.sum(calibration_labels == 1)),
                "heldout_evaluation_size": HELDOUT_SIZE,
                "Brier_score_before": raw_brier,
                "Brier_score_after": calibrated_brier,
                "Log_Loss_before": raw_log_loss,
                "Log_Loss_after": calibrated_log_loss,
                "improvement": "yes" if meaningful_improvement else "no",
            }
        ]
    )
    calibration_metadata.to_csv(
        os.path.join(MODEL_DIR, "calibration_metadata.csv"),
        index=False,
    )

    if meaningful_improvement:
        joblib.dump(
            {
                "base_model": model,
                "vectorizer": vectorizer,
                "calibrator": calibrator,
                "calibration_method": "Platt sigmoid on logit of positive probability",
            },
            os.path.join(MODEL_DIR, "calibrated_logistic_regression.pkl"),
        )
        probability_output = "calibrated probabilities"
    else:
        calibrated_path = os.path.join(
            MODEL_DIR, "calibrated_logistic_regression.pkl"
        )
        if os.path.exists(calibrated_path):
            os.remove(calibrated_path)
        probability_output = "raw Logistic Regression probabilities"

    positive_features, negative_features, combined_features = (
        extract_feature_tables(model, vectorizer)
    )
    positive_features.to_csv(
        os.path.join(EVALUATION_DIR, "top_positive_features.csv"),
        index=False,
    )
    negative_features.to_csv(
        os.path.join(EVALUATION_DIR, "top_negative_features.csv"),
        index=False,
    )
    combined_features.to_csv(
        os.path.join(EVALUATION_DIR, "top_sentiment_features.csv"),
        index=False,
    )
    write_feature_plot(combined_features)

    example_reviews = [
        "The battery life is excellent and the phone works perfectly.",
        "The screen broke after two days and the product is terrible.",
        "The product is okay, but the battery could be better.",
        "The battery lasts all day but the screen is terrible.",
    ]
    demo_rows = []
    for review in example_reviews:
        result = explain_prediction(
            review,
            model,
            vectorizer,
            calibrator if meaningful_improvement else None,
        )
        demo_rows.append(
            {
                "review": review,
                "prediction": result["Prediction"],
                "confidence": result["Confidence"],
                "positive_probability": result["Positive Probability"],
                "negative_probability": result["Negative Probability"],
                "positive_contributions": "; ".join(
                    f"{name}:{value:.6f}"
                    for name, value in result["Top Positive Contributions"]
                ),
                "negative_contributions": "; ".join(
                    f"{name}:{abs(value):.6f}"
                    for name, value in result["Top Negative Contributions"]
                ),
            }
        )
        print(
            f"\nReview: {review}\n"
            f"Prediction: {result['Prediction']}\n"
            f"Confidence: {result['Confidence']:.4%}\n"
            f"Positive probability: {result['Positive Probability']:.4%}\n"
            f"Negative probability: {result['Negative Probability']:.4%}\n"
            "Top positive contributing features: "
            + (", ".join(name for name, _ in result["Top Positive Contributions"]) or "None")
            + "\n"
            "Top negative contributing features: "
            + (", ".join(name for name, _ in result["Top Negative Contributions"]) or "None"),
            flush=True,
        )

    pd.DataFrame(demo_rows).to_csv(
        os.path.join(EVALUATION_DIR, "explainability_demo_results.csv"),
        index=False,
    )
    write_low_confidence_report()

    if meaningful_improvement:
        improvement_text = "YES"
    else:
        improvement_text = "NO"

    report = [
        "CONFIDENCE CALIBRATION REPORT",
        "",
        "Calibration means adjusting a classifier's output probabilities so that",
        "a stated probability better matches observed outcome frequency.",
        "A high probability is not automatically a probability of correctness;",
        "confidence means the maximum class probability, while correctness is a",
        "separate, class-conditioned measure.",
        "",
        "Data handling:",
        "- Calibration used validation.parquet only.",
        "- The test set was not read or used.",
        "- The existing Logistic Regression model was not retrained.",
        "- Existing TF-IDF vectorizer was not refitted.",
        f"- Calibration subset: {CALIBRATION_SIZE:,} stratified validation rows.",
        f"- Calibration class distribution: "
        f"Negative={int(np.sum(calibration_labels == 0)):,}, "
        f"Positive={int(np.sum(calibration_labels == 1)):,}.",
        f"- Disjoint heldout evaluation subset: {HELDOUT_SIZE:,} rows.",
        f"- Random seed: {RANDOM_STATE}.",
        "",
        "Raw Logistic Regression:",
        f"- Brier score: {raw_brier:.8f}",
        f"- Log loss: {raw_log_loss:.8f}",
        "",
        "Calibrated Logistic Regression:",
        f"- Method: Platt sigmoid using the logit of the positive probability.",
        f"- Brier score: {calibrated_brier:.8f}",
        f"- Log loss: {calibrated_log_loss:.8f}",
        f"- Meaningful improvement: {improvement_text}",
        "",
        "Decision:",
        f"- Future application should use {probability_output}.",
        "- No existing final-test artifact was overwritten.",
    ]
    with open(
        os.path.join(REPORT_DIR, "Confidence_Calibration_Report.txt"),
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write("\n".join(report))

    print(
        f"\nStage 8 complete. Calibration improvement: {improvement_text}",
        flush=True,
    )


if __name__ == "__main__":
    main()
