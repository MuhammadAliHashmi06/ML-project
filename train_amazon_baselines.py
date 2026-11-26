import gc
import html
import os
import psutil
import random
import re
import time
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
TRAIN_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "train.parquet")
VALIDATION_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "validation.parquet")
TEST_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "test.parquet")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "ML_Feature_Engineering")
MODEL_DIR = os.path.join(PROJECT_DIR, "ML_Models")
SAMPLE_DIR = os.path.join(OUTPUT_DIR, "samples")
STAT_DIR = os.path.join(OUTPUT_DIR, "statistics")
MODEL_SAVE_DIR = os.path.join(MODEL_DIR, "saved_models")
EVALUATION_DIR = os.path.join(MODEL_DIR, "evaluation")
REPORT_DIR = os.path.join(MODEL_DIR, "reports")

for directory in (
    SAMPLE_DIR,
    STAT_DIR,
    MODEL_SAVE_DIR,
    EVALUATION_DIR,
    REPORT_DIR,
):
    os.makedirs(directory, exist_ok=True)

RANDOM_STATE = 42
CHUNK_SIZE = 100_000
TRAIN_SUBSET_SIZE = 1_000_000
LABEL_NAMES = ["Negative", "Positive"]
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value):
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = CONTROL_RE.sub(" ", text)
    text = text.lower()
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def rss_gb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def sparse_approx_bytes(matrix):
    return (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )


def collect_stratified_train_subset(path):
    rng = random.Random(RANDOM_STATE)
    split_counts = {0: 306_655, 1: 693_345}
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    original_examples = {0: [], 1: []}
    cleaned_examples = {0: [], 1: []}

    parquet = pq.ParquetFile(path)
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
                raise RuntimeError(f"Unexpected label: {label}")
            label = int(label)
            seen[label] += 1
            current_count = seen[label]
            cleaned = clean_text(original)

            target = split_counts[label]
            if len(reservoirs[label]) < target:
                reservoirs[label].append(cleaned)
                if len(original_examples[label]) < 100:
                    original_examples[label].append(original)
                    cleaned_examples[label].append(cleaned)
            else:
                slot = rng.randint(1, current_count)
                if slot <= target:
                    replace_index = rng.randrange(target)
                    reservoirs[label][replace_index] = cleaned
                    if replace_index < 100:
                        original_examples[label] = []
                        cleaned_examples[label] = []

        del frame
        gc.collect()
        if batch_number % 25 == 0:
            print(
                f"Scanned training batches: {batch_number}; "
                f"RSS={rss_gb():.2f} GB",
                flush=True,
            )

    texts = reservoirs[0] + reservoirs[1]
    labels = np.concatenate([
        np.zeros(len(reservoirs[0]), dtype=np.int8),
        np.ones(len(reservoirs[1]), dtype=np.int8),
    ])

    sample_original = []
    sample_cleaned = []
    sample_labels = []
    for label in (0, 1):
        count = min(50, len(reservoirs[label]))
        positions = rng.sample(range(len(reservoirs[label])), count)
        for position in positions:
            sample_original.append(reservoirs[label][position])
            sample_cleaned.append(reservoirs[label][position])
            sample_labels.append(label)

    order = rng.sample(range(len(texts)), len(texts))
    texts = [texts[position] for position in order]
    labels = labels[order]

    # Capture original text for a separate, reproducible early-sample pass.
    sample_original = []
    sample_cleaned = []
    sample_labels = []
    sample_positions_remaining = {0: 50, 1: 50}
    rng2 = random.Random(RANDOM_STATE + 1)
    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["review_body", "label"],
        use_threads=True,
    ):
        frame = batch.to_pandas()
        for original, label in zip(frame["review_body"], frame["label"]):
            label = int(label)
            if sample_positions_remaining[label] <= 0:
                continue
            if rng2.random() < 0.002:
                sample_original.append(str(original))
                sample_cleaned.append(clean_text(original))
                sample_labels.append(label)
                sample_positions_remaining[label] -= 1
            if sum(sample_positions_remaining.values()) == 0:
                break
        if sum(sample_positions_remaining.values()) == 0:
            break

    import pandas as pd
    pd.DataFrame({
        "original_review": sample_original,
        "cleaned_review": sample_cleaned,
        "label": sample_labels,
    }).to_csv(
        os.path.join(SAMPLE_DIR, "preprocessing_examples.csv"),
        index=False,
    )

    del reservoirs
    gc.collect()
    return texts, labels, seen


def evaluate_chunks(model, model_name, vectorizer, path):
    true_chunks = []
    predicted_chunks = []
    parquet = pq.ParquetFile(path)
    elapsed_start = time.perf_counter()

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=["review_body", "label"],
            use_threads=True,
        ),
        start=1,
    ):
        frame = batch.to_pandas()
        cleaned = [clean_text(value) for value in frame["review_body"]]
        matrix = vectorizer.transform(cleaned)
        predictions = model.predict(matrix)
        true_chunks.append(frame["label"].to_numpy(dtype=np.int8))
        predicted_chunks.append(predictions.astype(np.int8))
        del frame, cleaned, matrix, predictions
        gc.collect()
        if batch_number % 5 == 0:
            print(
                f"{model_name}: transformed validation batch {batch_number}; "
                f"RSS={rss_gb():.2f} GB",
                flush=True,
            )

    prediction_time = time.perf_counter() - elapsed_start
    y_true = np.concatenate(true_chunks)
    y_pred = np.concatenate(predicted_chunks)
    del true_chunks, predicted_chunks
    gc.collect()

    accuracy = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set_xticks([0, 1], LABEL_NAMES)
    axis.set_yticks([0, 1], LABEL_NAMES)
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")
    axis.set_title(f"Confusion Matrix - {model_name}")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(cm[row, column]), ha="center", va="center")
    fig.tight_layout()
    cm_path = os.path.join(
        EVALUATION_DIR,
        f"confusion_matrix_{model_name.lower().replace(' ', '_').replace('-', '_')}.png",
    )
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )

    del y_true, y_pred
    gc.collect()
    return {
        "Accuracy": float(accuracy),
        "Precision_Macro": float(precision_macro),
        "Recall_Macro": float(recall_macro),
        "F1_Macro": float(f1_macro),
        "Precision_Weighted": float(precision_weighted),
        "Recall_Weighted": float(recall_weighted),
        "F1_Weighted": float(f1_weighted),
        "Prediction_Time": float(prediction_time),
        "Negative_Precision": float(per_precision[0]),
        "Negative_Recall": float(per_recall[0]),
        "Negative_F1": float(per_f1[0]),
        "Positive_Precision": float(per_precision[1]),
        "Positive_Recall": float(per_recall[1]),
        "Positive_F1": float(per_f1[1]),
        "Support_Negative": int(per_support[0]),
        "Support_Positive": int(per_support[1]),
        "Confusion_Matrix": cm.tolist(),
        "Classification_Report": report,
    }


def main():
    start_time = datetime.now()
    log_lines = [
        f"Start time: {start_time.isoformat()}",
        f"Available RAM at process start: {psutil.virtual_memory().total / (1024 ** 3):.2f} GB",
        f"Training split: {TRAIN_PATH}",
        f"Validation split: {VALIDATION_PATH}",
        f"Test split not read: {TEST_PATH}",
    ]
    print("Collecting a deterministic 1M-row stratified training subset.", flush=True)

    train_text, train_labels, seen = collect_stratified_train_subset(TRAIN_PATH)
    log_lines.extend([
        f"Full training rows available: 11,387,935",
        f"Training subset rows used: {len(train_text)}",
        f"Training subset negative rows: {int(np.sum(train_labels == 0))}",
        f"Training subset positive rows: {int(np.sum(train_labels == 1))}",
        "Subset sampling: reservoir sampling by label, 306,655 negative / 693,345 positive",
    ])

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        max_features=100_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    fit_start = time.perf_counter()
    x_train = vectorizer.fit_transform(train_text)
    fit_time = time.perf_counter() - fit_start
    log_lines.extend([
        f"TF-IDF fit time: {fit_time:.2f} seconds",
        f"TF-IDF features: {len(vectorizer.vocabulary_)}",
        f"X_train shape: {x_train.shape}",
        f"X_train non-zero elements: {x_train.nnz}",
        f"X_train approximate sparse bytes: {sparse_approx_bytes(x_train)}",
        f"RSS after TF-IDF fit/train transform: {rss_gb():.2f} GB",
    ])

    import pandas as pd
    pd.DataFrame([{
        "ngram_range": "(1, 2)",
        "min_df": 5,
        "max_df": 0.95,
        "max_features": 100_000,
        "sublinear_tf": True,
        "learned_vocabulary_features": len(vectorizer.vocabulary_),
        "fit_samples": len(train_text),
        "full_training_rows": 11_387_935,
        "train_subset_used": True,
    }]).to_csv(
        os.path.join(STAT_DIR, "tfidf_configuration.csv"),
        index=False,
    )

    models_dir = os.path.join(OUTPUT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_path)

    del train_text
    gc.collect()

    model_specs = [
        (
            "Logistic Regression",
            LogisticRegression(
                solver="lbfgs",
                max_iter=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "Linear SVM",
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
                dual="auto",
            ),
        ),
        (
            "Naive Bayes",
            MultinomialNB(alpha=1.0),
        ),
    ]

    comparison_rows = []
    metadata_rows = []
    report_sections = []

    for model_name, model in model_specs:
        print(f"Training {model_name}...", flush=True)
        train_start = time.perf_counter()
        model.fit(x_train, train_labels)
        training_time = time.perf_counter() - train_start

        safe_name = model_name.lower().replace(" ", "_").replace("-", "_")
        model_path = os.path.join(MODEL_SAVE_DIR, f"{safe_name}.pkl")
        joblib.dump(model, model_path)

        print(f"Evaluating {model_name} on validation chunks...", flush=True)
        metrics = evaluate_chunks(model, model_name, vectorizer, VALIDATION_PATH)

        comparison_rows.append({
            "Model": model_name,
            "Accuracy": metrics["Accuracy"],
            "Precision_Macro": metrics["Precision_Macro"],
            "Recall_Macro": metrics["Recall_Macro"],
            "F1_Macro": metrics["F1_Macro"],
            "Precision_Weighted": metrics["Precision_Weighted"],
            "Recall_Weighted": metrics["Recall_Weighted"],
            "F1_Weighted": metrics["F1_Weighted"],
            "Training_Time": training_time,
            "Prediction_Time": metrics["Prediction_Time"],
            "Negative_Precision": metrics["Negative_Precision"],
            "Negative_Recall": metrics["Negative_Recall"],
            "Negative_F1": metrics["Negative_F1"],
            "Positive_Precision": metrics["Positive_Precision"],
            "Positive_Recall": metrics["Positive_Recall"],
            "Positive_F1": metrics["Positive_F1"],
        })
        metadata_rows.append({
            "model_name": model_name,
            "training_data_size": len(train_labels),
            "feature_count": len(vectorizer.vocabulary_),
            "validation_accuracy": metrics["Accuracy"],
            "validation_f1": metrics["F1_Macro"],
            "training_time": training_time,
            "model_file": model_path,
        })
        report_sections.append(
            f"{model_name}\n"
            f"- Accuracy: {metrics['Accuracy']:.4f}\n"
            f"- Macro precision: {metrics['Precision_Macro']:.4f}\n"
            f"- Macro recall: {metrics['Recall_Macro']:.4f}\n"
            f"- Macro F1: {metrics['F1_Macro']:.4f}\n"
            f"- Weighted F1: {metrics['F1_Weighted']:.4f}\n"
            f"- Negative precision/recall/F1: "
            f"{metrics['Negative_Precision']:.4f}/"
            f"{metrics['Negative_Recall']:.4f}/{metrics['Negative_F1']:.4f}\n"
            f"- Positive precision/recall/F1: "
            f"{metrics['Positive_Precision']:.4f}/"
            f"{metrics['Positive_Recall']:.4f}/{metrics['Positive_F1']:.4f}\n"
            f"- Training time: {training_time:.2f} seconds\n"
            f"- Validation prediction time: {metrics['Prediction_Time']:.2f} seconds\n"
            f"- Confusion matrix [[TN, FP], [FN, TP]]: "
            f"{metrics['Confusion_Matrix']}\n"
            f"- Classification report:\n{metrics['Classification_Report']}\n"
        )
        del model
        gc.collect()

    del x_train, train_labels
    gc.collect()

    import pandas as pd
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "F1_Macro",
        ascending=False,
    )
    comparison_path = os.path.join(
        EVALUATION_DIR,
        "validation_model_comparison.csv",
    )
    comparison.to_csv(comparison_path, index=False)
    pd.DataFrame(metadata_rows).to_csv(
        os.path.join(MODEL_SAVE_DIR, "model_metadata.csv"),
        index=False,
    )

    best = comparison.iloc[0]
    report_lines = [
        "BASELINE MODEL REPORT",
        "=====================",
        "",
        "What was done",
        "- Reused the completed leakage-safe train/validation/test split.",
        "- Used only review_body as text and label as target.",
        "- Never opened or transformed the test set.",
        "- Applied only basic text cleaning: HTML decoding, lowercase, control-character removal, and whitespace normalization.",
        "- Preserved meaningful words and did not remove negation terms or perform stemming/lemmatization.",
        "",
        "Hardware and memory safety",
        f"- Available RAM: {psutil.virtual_memory().total / (1024 ** 3):.2f} GB.",
        "- A full 11.387M-row training TF-IDF matrix was not created because sparse 100K-feature storage and validation/model working memory were not safe within available RAM.",
        "- Used a 1M-row deterministic stratified reservoir subset of the training split: 306,655 negative and 693,345 positive.",
        "- TF-IDF was fit only on this training-only subset.",
        "- Validation was transformed and predicted in 100,000-row chunks; no validation matrix was fit.",
        "- Sparse matrices and float32 TF-IDF values were used; no dense conversion was performed.",
        "",
        "TF-IDF configuration",
        "- ngram_range=(1, 2)",
        "- min_df=5",
        "- max_df=0.95",
        "- max_features=100000",
        "- sublinear_tf=True",
        f"- Actual learned vocabulary size: {len(joblib.load(vectorizer_path).vocabulary_)}",
        "",
        "Validation results",
    ]
    report_lines.extend(report_sections)
    report_lines.extend([
        "",
        "Best baseline",
        f"- Best model: {best['Model']}",
        f"- Selection metric: F1_Macro",
        f"- F1_Macro: {best['F1_Macro']:.4f}",
        f"- Accuracy: {best['Accuracy']:.4f}",
        "",
        "Limitations",
        "- The classical baselines used a 1M-row subset of the 11.387M-row training split due to RAM limits.",
        "- Results describe this hardware-safe subset and should not be considered a full-training-set result.",
        "- Validation was used only for baseline comparison.",
        "- The test set remains untouched for the next stage.",
        "",
        "Next step",
        "- If a larger-memory environment is available, retrain on the full training split and compare.",
        "- After baseline comparison and justified tuning, evaluate the selected model once on test data.",
        "- Do not run BERT/DistilBERT until the classical baseline stage and test protocol are complete.",
        "",
    ])
    report_path = os.path.join(REPORT_DIR, "Baseline_Model_Report.txt")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines))

    end_time = datetime.now()
    log_lines.extend([
        f"End time: {end_time.isoformat()}",
        f"Vectorizer path: {vectorizer_path}",
        f"Comparison path: {comparison_path}",
        f"Report path: {report_path}",
        "Test set read: NO",
        "Original CSV modified: NO",
        "Completion status: COMPLETED",
    ])
    log_path = os.path.join(OUTPUT_DIR, "logs")
    os.makedirs(log_path, exist_ok=True)
    log_path = os.path.join(log_path, "baseline_training_log.txt")
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(log_lines))

    print(comparison.to_string(index=False))
    print(f"BEST: {best['Model']} by F1_Macro={best['F1_Macro']:.4f}")
    print(f"Vectorizer: {vectorizer_path}")
    print(f"Comparison: {comparison_path}")
    print(f"Report: {report_path}")
    print("TEST SET USED: NO")


if __name__ == "__main__":
    main()
