import gc
import heapq
import html
import os
import random
import re
import time
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
TEST_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "test.parquet")
MODEL_PATH = os.path.join(
    PROJECT_DIR, "ML_Models", "saved_models", "best_logistic_regression.pkl"
)
VECTORIZER_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Feature_Engineering",
    "models",
    "tfidf_vectorizer.pkl",
)
METADATA_PATH = os.path.join(
    PROJECT_DIR, "ML_Models", "saved_models", "best_model_metadata.csv"
)
TUNING_RESULTS_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Models",
    "evaluation",
    "logistic_regression_tuning_results.csv",
)
EVALUATION_DIR = os.path.join(PROJECT_DIR, "ML_Models", "evaluation")
REPORT_DIR = os.path.join(PROJECT_DIR, "ML_Models", "reports")

EXPECTED_TEST_ROWS = 1_427_288
CHUNK_SIZE = 50_000
RANDOM_STATE = 42
LABEL_IDS = [0, 1]
LABEL_NAMES = ["Negative", "Positive"]
ERROR_SAMPLE_SIZE = 500
LOW_CONFIDENCE_SIZE = 100
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value):
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = CONTROL_RE.sub(" ", text)
    text = text.lower()
    return WHITESPACE_RE.sub(" ", text).strip()


def verify_saved_artifacts(model, vectorizer, metadata, tuning_results):
    params = model.get_params()
    expected_params = {"C": 1.0, "class_weight": None}
    for name, expected in expected_params.items():
        if params[name] != expected:
            raise RuntimeError(
                f"Unexpected saved model parameter {name}: {params[name]!r}"
            )
    if model.classes_.tolist() != LABEL_IDS:
        raise RuntimeError(f"Unexpected model classes: {model.classes_.tolist()}")
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("The selected model does not support predict_proba.")

    vectorizer_params = vectorizer.get_params()
    expected_vectorizer = {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "min_df": 5,
        "max_df": 0.95,
        "max_features": 100_000,
        "sublinear_tf": True,
    }
    for name, expected in expected_vectorizer.items():
        actual = vectorizer_params[name]
        if actual != expected:
            raise RuntimeError(
                f"Unexpected vectorizer parameter {name}: {actual!r}"
            )

    selected = tuning_results.loc[
        (tuning_results["C"] == 1.0)
        & (tuning_results["class_weight"] == "None (unweighted)")
    ]
    if len(selected) != 1:
        raise RuntimeError("Could not uniquely find the selected validation result.")
    selected = selected.iloc[0]
    if len(vectorizer.vocabulary_) != int(metadata["tfidf_feature_count"]):
        raise RuntimeError("Vectorizer feature count differs from saved metadata.")

    return selected


def class_distribution(values):
    counts = np.bincount(values.astype(np.int64), minlength=2)
    total = int(counts.sum())
    return [
        {
            "Label": LABEL_NAMES[label],
            "Count": int(counts[label]),
            "Percentage": float(counts[label] / total * 100),
        }
        for label in LABEL_IDS
    ]


def make_plots(confusion, confidence_counts):
    confusion_path = os.path.join(
        EVALUATION_DIR, "final_test_confusion_matrix.png"
    )
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set_xticks([0, 1], LABEL_NAMES)
    axis.set_yticks([0, 1], LABEL_NAMES)
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("Actual Label")
    axis.set_title("Final Test Confusion Matrix")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{confusion[row, column]:,}",
                ha="center",
                va="center",
            )
    fig.tight_layout()
    fig.savefig(confusion_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    confidence_path = os.path.join(
        EVALUATION_DIR, "confidence_distribution.png"
    )
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(
        confidence_counts["Confidence_Bin"],
        confidence_counts["Count"],
        color="#4472C4",
    )
    axis.set_title("Final Test Prediction Confidence")
    axis.set_xlabel("Maximum class probability")
    axis.set_ylabel("Number of predictions")
    axis.ticklabel_format(axis="y", style="plain")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(confidence_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(EVALUATION_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    started_at = datetime.now()
    parquet = pq.ParquetFile(TEST_PATH)
    test_rows = parquet.metadata.num_rows
    if test_rows != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Unexpected test row count: {test_rows:,} != {EXPECTED_TEST_ROWS:,}"
        )

    print(f"Loading selected model and saved vectorizer; RAM available="
          f"{psutil.virtual_memory().available / 1024**3:.2f} GB", flush=True)
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metadata_frame = pd.read_csv(METADATA_PATH)
    if len(metadata_frame) != 1:
        raise RuntimeError("Expected exactly one saved best-model metadata row.")
    metadata = metadata_frame.iloc[0]
    tuning_results = pd.read_csv(TUNING_RESULTS_PATH)
    validation = verify_saved_artifacts(
        model, vectorizer, metadata, tuning_results
    )
    feature_count = len(vectorizer.vocabulary_)

    actual = np.empty(test_rows, dtype=np.uint8)
    predicted = np.empty(test_rows, dtype=np.uint8)
    confidence = np.empty(test_rows, dtype=np.float64)
    misclassified_sample = []
    low_confidence_heap = []
    random_generator = random.Random(RANDOM_STATE)
    misclassified_seen = 0
    processed_rows = 0
    batch_count = 0
    started_processing = time.perf_counter()

    print(
        f"Evaluating {test_rows:,} rows in {CHUNK_SIZE:,}-row chunks; "
        "test data will only be transformed and predicted.",
        flush=True,
    )
    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["review_body", "label"],
        use_threads=True,
    ):
        frame = batch.to_pandas()
        batch_size = len(frame)
        if frame["label"].isna().any():
            raise RuntimeError("Null labels found; refusing to drop test rows.")
        true_chunk = frame["label"].to_numpy(dtype=np.uint8, copy=False)
        if not np.isin(true_chunk, LABEL_IDS).all():
            raise RuntimeError("Unexpected label value found in test data.")

        cleaned_text = [clean_text(value) for value in frame["review_body"]]
        sparse_matrix = vectorizer.transform(cleaned_text)
        probabilities = model.predict_proba(sparse_matrix)
        predicted_chunk = model.classes_[np.argmax(probabilities, axis=1)]
        confidence_chunk = np.max(probabilities, axis=1)
        if not np.isfinite(confidence_chunk).all():
            raise RuntimeError("Non-finite prediction confidence encountered.")
        if ((confidence_chunk < 0.5) | (confidence_chunk > 1.0)).any():
            raise RuntimeError("Prediction confidence is outside [0.5, 1.0].")

        start = processed_rows
        end = start + batch_size
        actual[start:end] = true_chunk
        predicted[start:end] = predicted_chunk.astype(np.uint8, copy=False)
        confidence[start:end] = confidence_chunk

        lowest_in_batch = np.argpartition(
            confidence_chunk,
            min(LOW_CONFIDENCE_SIZE - 1, batch_size - 1),
        )[: min(LOW_CONFIDENCE_SIZE, batch_size)]
        for local_index in lowest_in_batch:
            row_index = start + int(local_index)
            raw_review = frame["review_body"].iloc[int(local_index)]
            review = "" if raw_review is None else str(raw_review)
            confidence_value = float(confidence_chunk[local_index])
            heap_entry = (
                -confidence_value,
                -row_index,
                {
                    "review_body": review,
                    "actual_label": LABEL_NAMES[int(true_chunk[local_index])],
                    "predicted_label": LABEL_NAMES[int(predicted_chunk[local_index])],
                    "negative_probability": float(probabilities[local_index, 0]),
                    "positive_probability": float(probabilities[local_index, 1]),
                    "confidence": confidence_value,
                },
            )
            if len(low_confidence_heap) < LOW_CONFIDENCE_SIZE:
                heapq.heappush(low_confidence_heap, heap_entry)
            elif heap_entry[:2] > low_confidence_heap[0][:2]:
                heapq.heapreplace(low_confidence_heap, heap_entry)

        errors = np.flatnonzero(true_chunk != predicted_chunk)
        for local_index in errors:
            row_index = start + int(local_index)
            raw_review = frame["review_body"].iloc[int(local_index)]
            review = "" if raw_review is None else str(raw_review)
            error_record = {
                "review_body": review,
                "actual_label": LABEL_NAMES[int(true_chunk[local_index])],
                "predicted_label": LABEL_NAMES[int(predicted_chunk[local_index])],
                "prediction_probability": float(
                    probabilities[local_index, predicted_chunk[local_index]]
                ),
                "confidence": float(confidence_chunk[local_index]),
            }
            misclassified_seen += 1
            if len(misclassified_sample) < ERROR_SAMPLE_SIZE:
                misclassified_sample.append(error_record)
            else:
                replacement = random_generator.randrange(misclassified_seen)
                if replacement < ERROR_SAMPLE_SIZE:
                    misclassified_sample[replacement] = error_record

        processed_rows = end
        batch_count += 1
        del frame, cleaned_text, sparse_matrix, probabilities
        del true_chunk, predicted_chunk, confidence_chunk, lowest_in_batch
        if batch_count % 5 == 0 or processed_rows == test_rows:
            gc.collect()
            print(
                f"Processed {processed_rows:,}/{test_rows:,}; "
                f"errors={misclassified_seen:,}; "
                f"RSS={psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GB",
                flush=True,
            )

    if processed_rows != test_rows:
        raise RuntimeError(
            f"Processed rows mismatch: {processed_rows:,} != {test_rows:,}"
        )
    predictions_generated = len(predicted)
    actual_labels = len(actual)
    if predictions_generated != test_rows or actual_labels != test_rows:
        raise RuntimeError("Prediction or actual-label count mismatch.")

    confusion = confusion_matrix(actual, predicted, labels=LABEL_IDS)
    accuracy = float(accuracy_score(actual, predicted))
    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            actual, predicted, average="macro", zero_division=0
        )
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            actual, predicted, average="weighted", zero_division=0
        )
    )
    per_precision, per_recall, per_f1, per_support = (
        precision_recall_fscore_support(
            actual, predicted, labels=LABEL_IDS, zero_division=0
        )
    )
    positive_precision, positive_recall, positive_f1, _ = (
        precision_recall_fscore_support(
            actual, predicted, average="binary", pos_label=1, zero_division=0
        )
    )
    report = classification_report(
        actual,
        predicted,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )

    bin_names = ["0.50-0.59", "0.60-0.69", "0.70-0.79", "0.80-0.89", "0.90-0.99", "1.00"]
    confidence_bins = np.zeros(len(bin_names), dtype=np.int64)
    for index, lower in enumerate((0.5, 0.6, 0.7, 0.8, 0.9)):
        upper = lower + 0.1
        confidence_bins[index] = int(
            np.count_nonzero((confidence >= lower) & (confidence < upper))
        )
    confidence_bins[5] = int(np.count_nonzero(confidence == 1.0))
    confidence_counts = pd.DataFrame(
        {
            "Confidence_Bin": bin_names,
            "Count": confidence_bins,
            "Percentage": confidence_bins / test_rows * 100,
        }
    )
    if int(confidence_bins.sum()) != test_rows:
        raise RuntimeError(
            "Confidence buckets do not account for every test prediction."
        )

    actual_distribution = class_distribution(actual)
    predicted_distribution = class_distribution(predicted)
    evaluation_metrics = {
        "Accuracy": accuracy,
        "Precision_Macro": float(precision_macro),
        "Recall_Macro": float(recall_macro),
        "F1_Macro": float(f1_macro),
        "Precision_Weighted": float(precision_weighted),
        "Recall_Weighted": float(recall_weighted),
        "F1_Weighted": float(f1_weighted),
    }

    results_path = os.path.join(EVALUATION_DIR, "final_test_results.csv")
    pd.DataFrame(
        [
            {
                "Model": "Logistic Regression",
                "TFIDF_Features": feature_count,
                "Test_Rows": test_rows,
                **evaluation_metrics,
                "Validation_Accuracy": float(validation["Accuracy"]),
                "Validation_Macro_F1": float(validation["F1_Macro"]),
            }
        ]
    ).to_csv(results_path, index=False)

    confusion_csv_path = os.path.join(
        EVALUATION_DIR, "final_test_confusion_matrix.csv"
    )
    pd.DataFrame(
        confusion,
        index=LABEL_NAMES,
        columns=LABEL_NAMES,
    ).rename_axis("Actual_Label").to_csv(confusion_csv_path)

    errors_path = os.path.join(
        EVALUATION_DIR, "misclassified_reviews_sample.csv"
    )
    pd.DataFrame(
        misclassified_sample,
        columns=[
            "review_body",
            "actual_label",
            "predicted_label",
            "prediction_probability",
            "confidence",
        ],
    ).to_csv(errors_path, index=False)

    confidence_csv_path = os.path.join(
        EVALUATION_DIR, "confidence_distribution.csv"
    )
    confidence_counts.to_csv(confidence_csv_path, index=False)

    low_confidence_path = os.path.join(
        EVALUATION_DIR, "low_confidence_reviews.csv"
    )
    lowest_confidence = [
        entry[2]
        for entry in sorted(
            low_confidence_heap,
            key=lambda item: (-item[0], -item[1]),
        )
    ]
    pd.DataFrame(
        lowest_confidence,
        columns=[
            "review_body",
            "actual_label",
            "predicted_label",
            "negative_probability",
            "positive_probability",
            "confidence",
        ],
    ).to_csv(low_confidence_path, index=False)

    validation_values = {
        "Accuracy": float(validation["Accuracy"]),
        "Macro Precision": float(validation["Precision_Macro"]),
        "Macro Recall": float(validation["Recall_Macro"]),
        "Macro F1": float(validation["F1_Macro"]),
        "Weighted F1": float(validation["F1_Weighted"]),
    }
    test_values = {
        "Accuracy": accuracy,
        "Macro Precision": float(precision_macro),
        "Macro Recall": float(recall_macro),
        "Macro F1": float(f1_macro),
        "Weighted F1": float(f1_weighted),
    }
    comparison = pd.DataFrame(
        [
            {
                "Metric": metric,
                "Validation": validation_values[metric],
                "Test": test_values[metric],
                "Difference": test_values[metric] - validation_values[metric],
            }
            for metric in validation_values
        ]
    )
    comparison_path = os.path.join(
        EVALUATION_DIR, "validation_vs_test.csv"
    )
    comparison.to_csv(comparison_path, index=False)

    make_plots(confusion, confidence_counts)

    actual_by_name = {item["Label"]: item for item in actual_distribution}
    predicted_by_name = {item["Label"]: item for item in predicted_distribution}
    elapsed = time.perf_counter() - started_processing
    confidence_mean = float(np.mean(confidence, dtype=np.float64))
    confidence_median = float(np.median(confidence))
    confidence_minimum = float(np.min(confidence))
    confidence_maximum = float(np.max(confidence))
    metric_differences = comparison["Difference"].to_numpy()
    accuracy_delta = float(metric_differences[0])
    macro_f1_delta = float(metric_differences[3])
    if abs(accuracy_delta) <= 0.01 and abs(macro_f1_delta) <= 0.01:
        comparison_interpretation = (
            "Validation and test differences are small (at most 1 percentage "
            "point for accuracy and Macro F1). This is evidence of similar "
            "held-out performance and no large observed performance drop; "
            "these metrics alone do not prove or rule out overfitting."
        )
    elif accuracy_delta < -0.01 or macro_f1_delta < -0.01:
        comparison_interpretation = (
            "Test performance is more than 1 percentage point below validation "
            "on at least one of accuracy or Macro F1. This is an observed "
            "performance drop, but the comparison alone does not establish "
            "its cause or prove overfitting."
        )
    else:
        comparison_interpretation = (
            "Test performance is more than 1 percentage point above validation "
            "on at least one of accuracy or Macro F1. This is an observed "
            "difference, not evidence that the test set was used for selection."
        )

    tfidf_configuration = (
        "analyzer=word; ngram_range=(1, 2); min_df=5; max_df=0.95; "
        "max_features=100000; sublinear_tf=True; dtype=float32"
    )
    report_lines = [
        "FINAL TEST EVALUATION REPORT",
        "============================",
        "",
        "Evaluation protocol",
        "- The test set was used ONLY for final evaluation after model selection.",
        "- The selected saved Logistic Regression and fitted TF-IDF vectorizer were loaded unchanged.",
        "- No model, vectorizer, or preprocessing vocabulary was fitted on test data.",
        "- No test results were used to tune or select a model.",
        "- Test data was read in chunks; TF-IDF matrices remained sparse and were discarded after each prediction batch.",
        f"- Test rows in Parquet: {test_rows:,}. Rows processed: {processed_rows:,}. Predictions: {predictions_generated:,}. Actual labels: {actual_labels:,}. Missing predictions: {test_rows - predictions_generated:,}.",
        f"- Batch size: {CHUNK_SIZE:,}; number of batches: {batch_count:,}.",
        f"- Test processing elapsed: {elapsed:.1f} seconds.",
        "",
        "1. Model used",
        "- Logistic Regression (C=1.0, class_weight=None, solver=lbfgs, max_iter=300).",
        "",
        "2. TF-IDF configuration",
        f"- {tfidf_configuration}",
        f"- Loaded feature count: {feature_count:,}.",
        "- Existing fitted vectorizer was used only with transform(); it was not refitted.",
        "",
        "3. Training data size",
        f"- {int(metadata['training_rows']):,} stratified training reviews (306,655 negative; 693,345 positive).",
        "",
        "4. Validation data size",
        f"- {int(metadata['validation_rows']):,} validation reviews.",
        "",
        "5. Test data size",
        f"- {test_rows:,} reviews.",
        "",
        "6. Validation performance",
        f"- Accuracy: {validation_values['Accuracy']:.6f}",
        f"- Macro Precision: {validation_values['Macro Precision']:.6f}",
        f"- Macro Recall: {validation_values['Macro Recall']:.6f}",
        f"- Macro F1: {validation_values['Macro F1']:.6f}",
        f"- Weighted F1: {validation_values['Weighted F1']:.6f}",
        "",
        "7. Final test performance",
        f"- Accuracy: {accuracy:.6f}",
        f"- Precision (positive class): {positive_precision:.6f}",
        f"- Recall (positive class): {positive_recall:.6f}",
        f"- F1-score (positive class): {positive_f1:.6f}",
        f"- Macro Precision: {precision_macro:.6f}",
        f"- Macro Recall: {recall_macro:.6f}",
        f"- Macro F1: {f1_macro:.6f}",
        f"- Weighted Precision: {precision_weighted:.6f}",
        f"- Weighted Recall: {recall_weighted:.6f}",
        f"- Weighted F1: {f1_weighted:.6f}",
        "",
        "8. Confusion matrix (rows=actual, columns=predicted; Negative, Positive)",
        f"                 Negative       Positive",
        f"Actual Negative  {confusion[0, 0]:,}       {confusion[0, 1]:,}",
        f"Actual Positive  {confusion[1, 0]:,}       {confusion[1, 1]:,}",
        "",
        "9. Class-wise performance",
        report,
        "Actual class distribution:",
    ]
    for label in LABEL_NAMES:
        item = actual_by_name[label]
        report_lines.append(
            f"- {label}: {item['Count']:,} ({item['Percentage']:.2f}%)"
        )
    report_lines.append("Predicted class distribution:")
    for label in LABEL_NAMES:
        item = predicted_by_name[label]
        report_lines.append(
            f"- {label}: {item['Count']:,} ({item['Percentage']:.2f}%)"
        )
    report_lines.extend(
        [
            "",
            "10. Confidence analysis",
            f"- Mean maximum class probability: {confidence_mean:.6f}",
            f"- Median maximum class probability: {confidence_median:.6f}",
            f"- Minimum: {confidence_minimum:.6f}",
            f"- Maximum: {confidence_maximum:.6f}",
            "- Confidence is the maximum of the two predicted class probabilities; it is not a calibrated probability of correctness.",
        ]
    )
    for row in confidence_counts.itertuples(index=False):
        report_lines.append(
            f"- {row.Confidence_Bin}: {int(row.Count):,} ({row.Percentage:.2f}%)"
        )
    report_lines.extend(
        [
            "",
            "11. Misclassification analysis",
            f"- Total errors: {test_rows - int(np.trace(confusion)):,}.",
            f"- Reproducible random sample saved: {len(misclassified_sample):,} (maximum {ERROR_SAMPLE_SIZE}; seed {RANDOM_STATE}).",
            f"- Lowest-confidence observations saved: {len(lowest_confidence):,}.",
            "- The error sample is a uniform reservoir sample among all misclassified test rows; the low-confidence file contains the 100 lowest-confidence rows overall.",
            "",
            "12. Validation vs test comparison",
            comparison.to_string(
                index=False,
                formatters={
                    "Validation": "{:.6f}".format,
                    "Test": "{:.6f}".format,
                    "Difference": "{:+.6f}".format,
                },
            ),
            f"- Interpretation: {comparison_interpretation}",
            "",
            "Limitations",
            "- The model was trained on a 1,000,000-row stratified subset of the training split rather than all training rows.",
            "- This evaluation measures performance on this held-out test split and may not represent other review sources or future data.",
            "- Confidence scores were not assessed for calibration; high confidence should not be interpreted as guaranteed correctness.",
            "- Error analysis includes a bounded random sample and the lowest-confidence reviews, not every error.",
            "",
            "Output files",
            f"- {results_path}",
            f"- {confusion_csv_path}",
            f"- {os.path.join(EVALUATION_DIR, 'final_test_confusion_matrix.png')}",
            f"- {errors_path}",
            f"- {confidence_csv_path}",
            f"- {os.path.join(EVALUATION_DIR, 'confidence_distribution.png')}",
            f"- {low_confidence_path}",
            f"- {comparison_path}",
            "",
            "Integrity checks",
            "- Test rows processed = predictions generated = actual labels = 1,427,288.",
            "- Missing predictions = 0; no test rows were silently dropped.",
            "- Model and vectorizer fit methods were never called.",
            "- The original dataset and test Parquet were read-only inputs.",
            "- Model was not changed after test results were obtained.",
            f"- Evaluation started: {started_at.isoformat()}",
            f"- Report generated: {datetime.now().isoformat()}",
        ]
    )
    report_path = os.path.join(REPORT_DIR, "Final_Test_Evaluation_Report.txt")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines) + "\n")

    print(f"Completed all {processed_rows:,} test rows with "
          f"{predictions_generated:,} predictions.", flush=True)
    print(f"Accuracy={accuracy:.6f}; Macro F1={f1_macro:.6f}; "
          f"Weighted F1={f1_weighted:.6f}; errors={misclassified_seen:,}",
          flush=True)
    print(f"Mean confidence={confidence_mean:.6f}; "
          f"median={confidence_median:.6f}; "
          f"low-confidence rows={len(lowest_confidence)}", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
