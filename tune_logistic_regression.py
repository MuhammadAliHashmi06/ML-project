import gc
import html
import os
import random
import re
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
TRAIN_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "train.parquet")
VALIDATION_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "validation.parquet")
VECTORIZER_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Feature_Engineering",
    "models",
    "tfidf_vectorizer.pkl",
)
BASELINE_RESULTS_PATH = os.path.join(
    PROJECT_DIR,
    "ML_Models",
    "evaluation",
    "validation_model_comparison.csv",
)
MODEL_DIR = os.path.join(PROJECT_DIR, "ML_Models", "saved_models")
EVALUATION_DIR = os.path.join(PROJECT_DIR, "ML_Models", "evaluation")
REPORT_DIR = os.path.join(PROJECT_DIR, "ML_Models", "reports")
RESULTS_PATH = os.path.join(
    EVALUATION_DIR,
    "logistic_regression_tuning_results.csv",
)
BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_logistic_regression.pkl",
)
METADATA_PATH = os.path.join(MODEL_DIR, "best_model_metadata.csv")
REPORT_PATH = os.path.join(
    REPORT_DIR,
    "Logistic_Regression_Tuning_Report.txt",
)

RANDOM_STATE = 42
CHUNK_SIZE = 100_000
TRAIN_SUBSET_SIZE = 1_000_000
CLASS_COUNTS = {0: 306_655, 1: 693_345}
TFIDF_CONFIGURATION = (
    "analyzer=word; ngram_range=(1, 2); min_df=5; max_df=0.95; "
    "max_features=100000; sublinear_tf=True; dtype=float32"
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


def collect_stratified_train_subset():
    rng = random.Random(RANDOM_STATE)
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    parquet = pq.ParquetFile(TRAIN_PATH)

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=["review_body", "label"],
            use_threads=True,
        ),
        start=1,
    ):
        frame = batch.to_pandas()
        for original, label in zip(frame["review_body"], frame["label"]):
            if label not in seen:
                raise RuntimeError(f"Unexpected label in training split: {label}")
            label = int(label)
            seen[label] += 1
            current_count = seen[label]
            target = CLASS_COUNTS[label]
            cleaned = clean_text(original)

            if len(reservoirs[label]) < target:
                reservoirs[label].append(cleaned)
            else:
                slot = rng.randint(1, current_count)
                if slot <= target:
                    replace_index = rng.randrange(target)
                    reservoirs[label][replace_index] = cleaned

        del frame
        if batch_number % 25 == 0:
            gc.collect()
            print(
                f"Scanned training batches: {batch_number}; "
                f"RSS={psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GB",
                flush=True,
            )

    if any(len(reservoirs[label]) != CLASS_COUNTS[label] for label in (0, 1)):
        raise RuntimeError(f"Unexpected training class counts: {seen}")

    texts = reservoirs[0] + reservoirs[1]
    labels = np.concatenate(
        [
            np.zeros(len(reservoirs[0]), dtype=np.int8),
            np.ones(len(reservoirs[1]), dtype=np.int8),
        ]
    )
    order = rng.sample(range(len(texts)), len(texts))
    texts = [texts[position] for position in order]
    labels = labels[order]
    del reservoirs
    gc.collect()
    return texts, labels, seen


def calculate_metrics(y_true, y_pred):
    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        )
    )
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_Macro": float(precision_macro),
        "Recall_Macro": float(recall_macro),
        "F1_Macro": float(f1_macro),
        "Precision_Weighted": float(precision_weighted),
        "Recall_Weighted": float(recall_weighted),
        "F1_Weighted": float(f1_weighted),
    }


def main():
    started_at = datetime.now()
    for directory in (MODEL_DIR, EVALUATION_DIR, REPORT_DIR):
        os.makedirs(directory, exist_ok=True)

    print("Collecting the same deterministic, stratified 1M training subset.", flush=True)
    train_text, train_labels, full_train_class_counts = (
        collect_stratified_train_subset()
    )
    if len(train_text) != TRAIN_SUBSET_SIZE:
        raise RuntimeError(f"Unexpected training subset size: {len(train_text)}")

    print("Loading the persisted baseline TF-IDF vectorizer.", flush=True)
    vectorizer = joblib.load(VECTORIZER_PATH)
    if len(vectorizer.vocabulary_) != 100_000:
        raise RuntimeError(
            f"Unexpected vectorizer feature count: {len(vectorizer.vocabulary_)}"
        )
    transform_start = time.perf_counter()
    x_train = vectorizer.transform(train_text)
    train_transform_time = time.perf_counter() - transform_start
    del train_text
    gc.collect()
    print(
        f"Training matrix: {x_train.shape}; nnz={x_train.nnz}; "
        f"transform={train_transform_time:.2f}s; "
        f"RSS={psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GB",
        flush=True,
    )

    configurations = [
        {"C": 0.5, "class_weight": "balanced"},
        {"C": 1.0, "class_weight": "balanced"},
        {"C": 2.0, "class_weight": "balanced"},
        {"C": 1.0, "class_weight": None},
    ]
    models = []
    training_times = []
    for configuration in configurations:
        model = LogisticRegression(
            C=configuration["C"],
            solver="lbfgs",
            max_iter=300,
            class_weight=configuration["class_weight"],
            random_state=RANDOM_STATE,
        )
        print(
            f"Training C={configuration['C']}, "
            f"class_weight={configuration['class_weight']}...",
            flush=True,
        )
        train_start = time.perf_counter()
        model.fit(x_train, train_labels)
        training_time = time.perf_counter() - train_start
        models.append(model)
        training_times.append(training_time)
        print(
            f"Fit completed in {training_time:.2f}s; "
            f"RSS={psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GB",
            flush=True,
        )

    del x_train, train_labels
    gc.collect()

    validation_rows = pq.ParquetFile(VALIDATION_PATH).metadata.num_rows
    true_chunks = []
    prediction_chunks = [[] for _ in configurations]
    prediction_times = [0.0 for _ in configurations]
    validation = pq.ParquetFile(VALIDATION_PATH)
    print(
        f"Evaluating all {len(configurations)} configurations on the same "
        f"{validation_rows:,}-row validation split in {CHUNK_SIZE:,}-row chunks.",
        flush=True,
    )
    for batch_number, batch in enumerate(
        validation.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=["review_body", "label"],
            use_threads=True,
        ),
        start=1,
    ):
        frame = batch.to_pandas()
        cleaned = [clean_text(value) for value in frame["review_body"]]
        x_validation = vectorizer.transform(cleaned)
        true_chunks.append(frame["label"].to_numpy(dtype=np.int8))

        for index, model in enumerate(models):
            prediction_start = time.perf_counter()
            predictions = model.predict(x_validation)
            prediction_times[index] += time.perf_counter() - prediction_start
            prediction_chunks[index].append(predictions.astype(np.int8, copy=False))

        del frame, cleaned, x_validation
        if batch_number % 5 == 0:
            gc.collect()
            print(
                f"Validation batches: {batch_number}; "
                f"RSS={psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GB",
                flush=True,
            )

    y_true = np.concatenate(true_chunks)
    if len(y_true) != validation_rows:
        raise RuntimeError(
            f"Validation row count mismatch: {len(y_true)} != {validation_rows}"
        )

    result_rows = []
    for index, configuration in enumerate(configurations):
        y_pred = np.concatenate(prediction_chunks[index])
        metrics = calculate_metrics(y_true, y_pred)
        result_rows.append(
            {
                **configuration,
                "class_weight": (
                    "None (unweighted)"
                    if configuration["class_weight"] is None
                    else "balanced"
                ),
                **metrics,
                "Training_Time": training_times[index],
                "Prediction_Time": prediction_times[index],
                "TFIDF_Configuration": TFIDF_CONFIGURATION,
                "TFIDF_Feature_Count": len(vectorizer.vocabulary_),
                "Training_Rows": TRAIN_SUBSET_SIZE,
                "Validation_Rows": validation_rows,
                "Random_Seed": RANDOM_STATE,
                "Training_Negative_Rows": CLASS_COUNTS[0],
                "Training_Positive_Rows": CLASS_COUNTS[1],
            }
        )
        del y_pred

    results = pd.DataFrame(result_rows).sort_values(
        "F1_Macro",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)
    results.to_csv(RESULTS_PATH, index=False)

    best_f1 = results["F1_Macro"].max()
    near_best = results[results["F1_Macro"] >= best_f1 - 0.0001]
    selected_row = near_best.sort_values(
        ["Training_Time", "class_weight", "C"],
        ascending=[True, True, True],
        kind="stable",
    ).iloc[0]
    selected_index = next(
        index
        for index, configuration in enumerate(configurations)
        if configuration["C"] == selected_row["C"]
        and (
            "None (unweighted)"
            if configuration["class_weight"] is None
            else configuration["class_weight"]
        )
        == selected_row["class_weight"]
    )
    selected_model = models[selected_index]
    joblib.dump(selected_model, BEST_MODEL_PATH)

    baseline = pd.read_csv(BASELINE_RESULTS_PATH)
    baseline = baseline.loc[baseline["Model"] == "Logistic Regression"]
    if len(baseline) != 1:
        raise RuntimeError("Could not uniquely locate baseline Logistic Regression.")
    baseline = baseline.iloc[0]
    accuracy_delta = float(selected_row["Accuracy"] - baseline["Accuracy"])
    macro_f1_delta = float(selected_row["F1_Macro"] - baseline["F1_Macro"])

    metadata = pd.DataFrame(
        [
            {
                "model_name": "Logistic Regression",
                "C": selected_row["C"],
                "class_weight": selected_row["class_weight"],
                "tfidf_feature_count": len(vectorizer.vocabulary_),
                "training_rows": TRAIN_SUBSET_SIZE,
                "validation_rows": validation_rows,
                "validation_accuracy": selected_row["Accuracy"],
                "validation_macro_f1": selected_row["F1_Macro"],
                "validation_weighted_f1": selected_row["F1_Weighted"],
                "training_time_seconds": selected_row["Training_Time"],
                "random_seed": RANDOM_STATE,
                "training_negative_rows": CLASS_COUNTS[0],
                "training_positive_rows": CLASS_COUNTS[1],
                "full_training_negative_rows": full_train_class_counts[0],
                "full_training_positive_rows": full_train_class_counts[1],
                "tfidf_configuration": TFIDF_CONFIGURATION,
            }
        ]
    )
    metadata.to_csv(METADATA_PATH, index=False)

    display_columns = [
        "C",
        "class_weight",
        "Accuracy",
        "Precision_Macro",
        "Recall_Macro",
        "F1_Macro",
        "Precision_Weighted",
        "Recall_Weighted",
        "F1_Weighted",
        "Training_Time",
        "Prediction_Time",
    ]
    table = results[display_columns].to_string(
        index=False,
        formatters={
            column: (lambda value: f"{value:.6f}")
            for column in display_columns
            if column not in ("C", "class_weight")
        },
    )
    selected_class_weight = (
        "None"
        if selected_row["class_weight"] == "None (unweighted)"
        else selected_row["class_weight"]
    )
    selected_configuration_name = (
        f"C={selected_row['C']}, class_weight={selected_class_weight}"
    )
    if len(near_best) > 1:
        selection_reason = (
            "The selected configuration was the fastest among configurations "
            "within 0.0001 Macro F1 of the maximum."
        )
    else:
        selection_reason = "The selected configuration had the highest validation Macro F1."

    report_lines = [
        "LOGISTIC REGRESSION CONTROLLED TUNING REPORT",
        "=============================================",
        "",
        "Protocol and reproducibility",
        "- Reused the existing leakage-safe train/validation split; no split was rerun.",
        "- Recreated the baseline's deterministic, label-stratified 1,000,000-row training subset.",
        f"- Random seed: {RANDOM_STATE}.",
        f"- Training subset class counts: negative={CLASS_COUNTS[0]:,}, positive={CLASS_COUNTS[1]:,}.",
        f"- Full training split class counts observed during sampling: negative={full_train_class_counts[0]:,}, positive={full_train_class_counts[1]:,}.",
        f"- Validation rows evaluated for every configuration: {validation_rows:,}.",
        "- Test set used: NO. Test data was not opened, transformed, predicted, or evaluated.",
        "- The original train/validation/test data files were read-only inputs; no source data was written.",
        "",
        "TF-IDF configuration (reused saved vectorizer)",
        f"- {TFIDF_CONFIGURATION}",
        f"- Actual features: {len(vectorizer.vocabulary_):,}.",
        "- Training features were generated as sparse matrices; validation was transformed in chunks.",
        "- No dense TF-IDF conversion was performed.",
        "",
        "Configurations tested",
        "- Baseline-weighted C sweep: C=0.5, 1.0, and 2.0 with class_weight=balanced.",
        "- Isolated class-weight comparison: C=1.0 with class_weight=None.",
        "- All configurations used solver=lbfgs, max_iter=300, and the same training subset/vectorizer.",
        "",
        "Validation results (sorted by Macro F1 descending)",
        "- Prediction time is the cumulative classifier predict() time across validation chunks; shared text cleaning and TF-IDF transformation are excluded.",
        table,
        "",
        "Model selection",
        f"- Selected configuration: {selected_configuration_name}.",
        "- Primary selection metric: validation Macro F1.",
        f"- Maximum validation Macro F1: {best_f1:.6f}.",
        f"- Selected validation Accuracy: {selected_row['Accuracy']:.6f}.",
        f"- Selected validation Macro F1: {selected_row['F1_Macro']:.6f}.",
        f"- Selected validation Weighted F1: {selected_row['F1_Weighted']:.6f}.",
        f"- {selection_reason}",
        f"- Selected model training time: {selected_row['Training_Time']:.2f} seconds.",
        f"- Selected model validation prediction time: {selected_row['Prediction_Time']:.2f} seconds.",
        "",
        "Comparison against original baseline Logistic Regression",
        f"- Original baseline: Accuracy={baseline['Accuracy']:.6f}, Macro F1={baseline['F1_Macro']:.6f}, Weighted F1={baseline['F1_Weighted']:.6f}.",
        f"- Tuned selected model: Accuracy={selected_row['Accuracy']:.6f}, Macro F1={selected_row['F1_Macro']:.6f}, Weighted F1={selected_row['F1_Weighted']:.6f}.",
        f"- Accuracy change: {accuracy_delta:+.6f}.",
        f"- Macro F1 change: {macro_f1_delta:+.6f}.",
        f"- Tuning {'improved' if macro_f1_delta > 0 else 'did not improve'} the baseline Macro F1.",
        "",
        "Saved outputs",
        f"- Results: {RESULTS_PATH}",
        f"- Selected model: {BEST_MODEL_PATH}",
        f"- Selected-model metadata: {METADATA_PATH}",
        "",
        f"Experiment started: {started_at.isoformat()}",
        f"Report generated: {datetime.now().isoformat()}",
    ]
    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines) + "\n")

    print("\n" + results[display_columns].to_string(index=False), flush=True)
    print(f"\nSelected: {selected_configuration_name}", flush=True)
    print(f"Results: {RESULTS_PATH}", flush=True)
    print(f"Best model: {BEST_MODEL_PATH}", flush=True)
    print(f"Report: {REPORT_PATH}", flush=True)
    print("TEST SET USED: NO", flush=True)


if __name__ == "__main__":
    main()
