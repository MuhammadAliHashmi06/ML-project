import gc
import html
import os
import random
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aspect_sentiment import ASPECT_MAPPING, analyze_review, clean_text


PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
TRAIN_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "train.parquet")
VALIDATION_PATH = os.path.join(PROJECT_DIR, "ML_Preparation", "validation.parquet")
EVALUATION_DIR = os.path.join(PROJECT_DIR, "ML_Models", "evaluation")
REPORT_DIR = os.path.join(PROJECT_DIR, "ML_Models", "reports")

RANDOM_STATE = 42
CHUNK_SIZE = 100_000
TRAIN_SAMPLE_SIZE = 50_000
VALIDATION_SAMPLE_SIZE = 200
CRITICAL_FILES = [
    os.path.join(PROJECT_DIR, "ML_Preparation", "test.parquet"),
    os.path.join(PROJECT_DIR, "ML_Models", "saved_models", "best_logistic_regression.pkl"),
    os.path.join(PROJECT_DIR, "ML_Feature_Engineering", "models", "tfidf_vectorizer.pkl"),
    os.path.join(PROJECT_DIR, "ML_Models", "evaluation", "final_test_results.csv"),
    os.path.join(PROJECT_DIR, "ML_Models", "evaluation", "final_test_confusion_matrix.csv"),
    os.path.join(PROJECT_DIR, "ML_Models", "evaluation", "confidence_distribution.csv"),
    os.path.join(PROJECT_DIR, "ML_Models", "evaluation", "low_confidence_reviews.csv"),
    os.path.join(PROJECT_DIR, "ML_Models", "evaluation", "misclassified_reviews_sample.csv"),
    os.path.join(PROJECT_DIR, "ML_Models", "evaluation", "validation_vs_test.csv"),
]


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stratified_train_reservoir(path, sample_size):
    rng = random.Random(RANDOM_STATE)
    parquet = pq.ParquetFile(path)
    total_rows = parquet.metadata.num_rows
    label_totals = {0: 0, 1: 0}
    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["label"],
        use_threads=True,
    ):
        counts = batch.to_pandas()["label"].value_counts()
        label_totals[0] += int(counts.get(0, 0))
        label_totals[1] += int(counts.get(1, 0))

    targets = {
        label: int(round(sample_size * label_totals[label] / total_rows))
        for label in (0, 1)
    }
    targets[1] = sample_size - targets[0]
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}

    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["review_body", "label"],
        use_threads=True,
    ):
        frame = batch.to_pandas()
        for review, label in zip(frame["review_body"], frame["label"]):
            label = int(label)
            seen[label] += 1
            target = targets[label]
            if len(reservoirs[label]) < target:
                reservoirs[label].append(str(review))
            else:
                slot = rng.randint(1, seen[label])
                if slot <= target:
                    reservoirs[label][rng.randrange(target)] = str(review)
        del frame
        gc.collect()

    texts = reservoirs[0] + reservoirs[1]
    order = list(range(len(texts)))
    rng.shuffle(order)
    return [texts[index] for index in order]


def stratified_validation_sample(path, sample_size):
    rng = random.Random(RANDOM_STATE)
    parquet = pq.ParquetFile(path)
    total_rows = parquet.metadata.num_rows
    label_totals = {0: 0, 1: 0}
    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["label"],
        use_threads=True,
    ):
        counts = batch.to_pandas()["label"].value_counts()
        label_totals[0] += int(counts.get(0, 0))
        label_totals[1] += int(counts.get(1, 0))

    targets = {
        label: int(round(sample_size * label_totals[label] / total_rows))
        for label in (0, 1)
    }
    targets[1] = sample_size - targets[0]
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}

    for batch in parquet.iter_batches(
        batch_size=CHUNK_SIZE,
        columns=["review_body", "label"],
        use_threads=True,
    ):
        frame = batch.to_pandas()
        for review, label in zip(frame["review_body"], frame["label"]):
            label = int(label)
            seen[label] += 1
            target = targets[label]
            if len(reservoirs[label]) < target:
                reservoirs[label].append((str(review), label))
            else:
                slot = rng.randint(1, seen[label])
                if slot <= target:
                    reservoirs[label][rng.randrange(target)] = (str(review), label)
        del frame
        gc.collect()

    rows = reservoirs[0] + reservoirs[1]
    rng.shuffle(rows)
    return rows


def save_mapping():
    rows = []
    for canonical, aliases in ASPECT_MAPPING.items():
        for alias in aliases:
            rows.append(
                {
                    "canonical_aspect": canonical,
                    "alias": alias,
                    "mapping_type": "Controlled hybrid vocabulary",
                }
            )
    pd.DataFrame(rows).to_csv(
        os.path.join(EVALUATION_DIR, "aspect_mapping.csv"),
        index=False,
    )
    return len(rows)


def discover_candidates(train_texts):
    candidates = {
        "battery life", "battery", "screen", "display", "camera",
        "photo", "sound", "audio", "speaker", "performance", "speed",
        "quality", "price", "value", "durable", "design", "size",
        "weight", "delivery", "shipping", "package", "easy",
        "customer service", "storage", "memory", "wifi", "bluetooth",
    }
    counts = {candidate: 0 for candidate in candidates}
    for review in train_texts:
        cleaned = clean_text(review)
        words = set(re.findall(r"[a-z]+(?:'[a-z]+)?", cleaned))
        for candidate in candidates:
            if candidate in cleaned:
                counts[candidate] += 1
    rows = [
        {"candidate_aspect": candidate, "training_mentions": count}
        for candidate, count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    pd.DataFrame(rows).to_csv(
        os.path.join(EVALUATION_DIR, "aspect_discovered_candidates.csv"),
        index=False,
    )


def aggregate_aspects(train_texts):
    rows = []
    for review in train_texts:
        analysis = analyze_review(review)
        for aspect in analysis["aspects"]:
            rows.append(
                {
                    "aspect": aspect["aspect"],
                    "sentiment": aspect["sentiment"],
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "Aspect", "Mentions", "Positive", "Negative", "Uncertain",
                "Positive_Percentage", "Negative_Percentage",
            ]
        )

    summary = (
        frame.groupby("aspect")
        .agg(Mentions=("sentiment", "size"))
        .reset_index()
        .rename(columns={"aspect": "Aspect"})
    )
    for sentiment in ("Positive", "Negative", "Uncertain"):
        counts = (
            frame.loc[frame["sentiment"] == sentiment]
            .groupby("aspect")
            .size()
            .to_dict()
        )
        summary[sentiment] = summary["Aspect"].map(counts).fillna(0).astype(int)
    summary["Positive_Percentage"] = (
        100.0 * summary["Positive"] / summary["Mentions"]
    ).round(2)
    summary["Negative_Percentage"] = (
        100.0 * summary["Negative"] / summary["Mentions"]
    ).round(2)
    summary = summary.sort_values(
        ["Mentions", "Aspect"], ascending=[False, True]
    )
    summary.to_csv(
        os.path.join(EVALUATION_DIR, "aspect_sentiment_summary.csv"),
        index=False,
    )

    frequency = summary[
        ["Aspect", "Mentions"]
    ].copy()
    frequency.to_csv(
        os.path.join(EVALUATION_DIR, "aspect_frequency.csv"),
        index=False,
    )
    return summary


def make_plots(summary):
    top = summary.head(12)

    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top["Aspect"], top["Mentions"], color="#4472C4")
    axis.invert_yaxis()
    axis.set_title("Top Aspects by Mention Count")
    axis.set_xlabel("Mentions")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(EVALUATION_DIR, "top_aspects.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    if not top.empty:
        fig, axis = plt.subplots(figsize=(11, 8))
        y = np.arange(len(top))
        axis.barh(y, top["Positive"], color="#2ca02c", label="Positive")
        axis.barh(
            y,
            top["Negative"],
            left=top["Positive"],
            color="#d62728",
            label="Negative",
        )
        axis.barh(
            y,
            top["Uncertain"],
            left=top["Positive"] + top["Negative"],
            color="#9E9E9E",
            label="Uncertain",
        )
        axis.set_yticks(y, top["Aspect"])
        axis.invert_yaxis()
        axis.set_title("Aspect Sentiment Distribution")
        axis.set_xlabel("Mentions")
        axis.legend()
        axis.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            os.path.join(EVALUATION_DIR, "aspect_sentiment_distribution.png"),
            dpi=250,
            bbox_inches="tight",
        )
        plt.close(fig)

    problematic = summary.sort_values(
        ["Negative_Percentage", "Negative", "Mentions"],
        ascending=[False, False, False],
    ).head(12)
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(
        problematic["Aspect"],
        problematic["Negative_Percentage"],
        color="#d62728",
    )
    axis.invert_yaxis()
    axis.set_title("Most Problematic Aspects by Negative Percentage")
    axis.set_xlabel("Negative percentage")
    axis.set_xlim(0, 100)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(EVALUATION_DIR, "problematic_aspects.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    positive = summary.sort_values(
        ["Positive_Percentage", "Positive", "Mentions"],
        ascending=[False, False, False],
    ).head(12)
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(
        positive["Aspect"],
        positive["Positive_Percentage"],
        color="#2ca02c",
    )
    axis.invert_yaxis()
    axis.set_title("Most Positively Discussed Aspects")
    axis.set_xlabel("Positive percentage")
    axis.set_xlim(0, 100)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(EVALUATION_DIR, "positive_aspects.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_demo_results():
    reviews = [
        "The battery is excellent.",
        "The screen is terrible.",
        "Fast performance and great camera, excellent build quality.",
        "The battery is excellent but the screen is terrible.",
        "The camera is excellent, performance is fast, but the battery drains quickly.",
        "The battery lasts all day but the screen is terrible.",
        "I received the product yesterday.",
        "It is okay.",
        "The phone arrived with a beautiful screen, but the battery is awful.",
        "The sound is clear and the speaker is great.",
    ]
    rows = []
    for review in reviews:
        analysis = analyze_review(review)
        if analysis["aspects"]:
            for aspect in analysis["aspects"]:
                rows.append(
                    {
                        "review": review,
                        "overall_sentiment": analysis["overall"]["sentiment"],
                        "overall_confidence": analysis["overall"]["confidence"],
                        "aspect": aspect["aspect"],
                        "aspect_sentiment": aspect["sentiment"],
                        "aspect_confidence": aspect["confidence"],
                        "positive_probability": aspect["positive_probability"],
                        "negative_probability": aspect["negative_probability"],
                        "context": aspect["context"],
                    }
                )
        else:
            rows.append(
                {
                    "review": review,
                    "overall_sentiment": analysis["overall"]["sentiment"],
                    "overall_confidence": analysis["overall"]["confidence"],
                    "aspect": "No recognized aspect",
                    "aspect_sentiment": "N/A",
                    "aspect_confidence": np.nan,
                    "positive_probability": np.nan,
                    "negative_probability": np.nan,
                    "context": "",
                }
            )
    pd.DataFrame(rows).to_csv(
        os.path.join(EVALUATION_DIR, "aspect_demo_results.csv"),
        index=False,
    )


def save_validation_sample(validation_rows):
    rows = []
    for review, overall_label in validation_rows:
        analysis = analyze_review(review)
        extracted = "; ".join(
            aspect["aspect"] for aspect in analysis["aspects"]
        ) or "No recognized aspect"
        predicted = "; ".join(
            f"{aspect['aspect']}:{aspect['sentiment']}"
            for aspect in analysis["aspects"]
        ) or "No recognized aspect"
        contexts = " | ".join(
            f"{aspect['aspect']}={aspect['context']}"
            for aspect in analysis["aspects"]
        )
        rows.append(
            {
                "review": review,
                "dataset_overall_label": "Positive" if overall_label == 1 else "Negative",
                "model_overall_sentiment": analysis["overall"]["sentiment"],
                "model_overall_confidence": analysis["overall"]["confidence"],
                "extracted_aspects": extracted,
                "predicted_aspect_sentiment": predicted,
                "context": contexts,
                "manual_aspect_check": "",
                "manual_aspect_sentiment_check": "",
                "manual_notes": "",
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(EVALUATION_DIR, "aspect_validation_sample.csv"),
        index=False,
    )


def write_report(
    train_sample_size,
    mapping_count,
    summary,
    validation_sample_size,
):
    top = summary.head(10)
    top_lines = [
        f"- {row['Aspect']}: {int(row['Mentions'])} mentions "
        f"(Positive={int(row['Positive'])}, Negative={int(row['Negative'])}, "
        f"Uncertain={int(row['Uncertain'])})"
        for _, row in top.iterrows()
    ]

    report = [
        "ASPECT-LEVEL SENTIMENT ANALYSIS REPORT",
        "",
        "Objective",
        "Add a reusable analytical layer that identifies mentioned product aspects",
        "and assigns separate positive, negative, or uncertain sentiment.",
        "",
        "Data restrictions",
        "- The original Amazon CSV was not modified.",
        "- The locked test parquet was not accessed or used.",
        "- The existing final Logistic Regression model was not retrained or modified.",
        "- The existing TF-IDF vectorizer was not refitted or modified.",
        f"- Development used the training split only; validation was used only for a",
        f"  human-reviewable sample.",
        "",
        "Representative sample",
        f"- Training reviews processed: {train_sample_size:,}",
        f"- Validation reviews sampled: {validation_sample_size:,}",
        "- Both samples were reproducible stratified reservoirs using seed 42.",
        "- The 50,000-review sample is a demonstration sample, not a full-dataset run.",
        "",
        "Aspect extraction",
        "- Hybrid method: controlled canonical aspect vocabulary plus training-sample",
        "  candidate discovery.",
        "- Aliases are explicitly mapped to canonical aspects; examples include",
        "  battery/battery life -> Battery and screen/display -> Screen/Display.",
        "- Extraction is rule-based and case-insensitive.",
        "- Every aspect is reported once per review in canonical form.",
        f"- Controlled mapping entries: {mapping_count}.",
        "",
        "Sentiment method",
        "- A 21-word local context window is extracted around each aspect mention.",
        "- The existing fitted TF-IDF vectorizer and Logistic Regression model score",
        "  the context. Stage 8 calibrated probabilities are used when available.",
        "- Confidence below 0.60 is treated as Uncertain.",
        "- A very short context without positive or negative cue words is also Uncertain.",
        "- This is not assumed to be full supervised aspect-level classification.",
        "",
        "Top aspects",
        *top_lines,
        "",
        "Validation",
        "- Aspect validation sample contains one row per sampled validation review.",
        "- It includes extracted aspects, predicted sentiment, context, and blank",
        "  manual review columns.",
        "- No aspect-level ground truth exists in the dataset.",
        "- Therefore no aspect-level accuracy or F1 is claimed.",
        "- The sample is useful for qualitative review and method debugging.",
        "",
        "Limitations",
        "- Controlled aliases cannot cover every domain term or colloquial phrase.",
        "- Local contexts may include words belonging to a neighboring aspect.",
        "- Conjunction and clause boundaries are not parsed with a full dependency parser.",
        "- The context model can inherit overall-review bias.",
        "- Uncertain does not represent a neutral class trained by the dataset.",
        "- The aggregation is based on a 50,000-review training demonstration sample.",
        "",
        "Files",
        "- aspect_mapping.csv",
        "- aspect_discovered_candidates.csv",
        "- aspect_validation_sample.csv",
        "- aspect_demo_results.csv",
        "- aspect_frequency.csv",
        "- aspect_sentiment_summary.csv",
        "- top_aspects.png",
        "- aspect_sentiment_distribution.png",
        "- problematic_aspects.png",
        "- positive_aspects.png",
    ]
    with open(
        os.path.join(REPORT_DIR, "Aspect_Level_Sentiment_Report.txt"),
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write("\n".join(report))


def main():
    os.makedirs(EVALUATION_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    before = {path: sha256_file(path) for path in CRITICAL_FILES}
    train_texts = stratified_train_reservoir(TRAIN_PATH, TRAIN_SAMPLE_SIZE)
    discover_candidates(train_texts)
    mapping_count = save_mapping()
    summary = aggregate_aspects(train_texts)
    make_plots(summary)
    save_demo_results()

    validation_rows = stratified_validation_sample(
        VALIDATION_PATH,
        VALIDATION_SAMPLE_SIZE,
    )
    save_validation_sample(validation_rows)
    write_report(
        TRAIN_SAMPLE_SIZE,
        mapping_count,
        summary,
        VALIDATION_SAMPLE_SIZE,
    )

    after = {path: sha256_file(path) for path in CRITICAL_FILES}
    unchanged = all(before[path] == after[path] for path in CRITICAL_FILES)
    if not unchanged:
        raise RuntimeError("A critical locked artifact changed during Stage 9.")

    print(
        f"Processed {len(train_texts):,} training reviews "
        f"and {len(validation_rows):,} validation reviews.",
        flush=True,
    )
    print("Locked critical artifact hashes unchanged.", flush=True)
    print("Stage 9 pipeline complete.", flush=True)


if __name__ == "__main__":
    main()
