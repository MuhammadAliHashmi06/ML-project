import os
import re
import html
import atexit
import hashlib
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DATA_PATH = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject\archive\Massive Amazon Reviews Collection (14M Lines) for NLP Projects.csv"
PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "EDA_Results")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
STAT_DIR = os.path.join(OUTPUT_DIR, "statistics")
SAMPLE_DIR = os.path.join(OUTPUT_DIR, "samples")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
CHUNK_SIZE = 100_000
SAMPLE_SIZE = 100_000
RANDOM_STATE = 42
START_TIME = datetime.now()

for folder in (REPORT_DIR, PLOT_DIR, STAT_DIR, SAMPLE_DIR, LOG_DIR):
    os.makedirs(folder, exist_ok=True)

warnings = []
errors = []


def savefig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def text_stats(text):
    if pd.isna(text):
        return 0, 0
    value = str(text)
    return len(value), len(value.split())


# First chunk establishes and validates the known source schema.
probe = pd.read_csv(DATA_PATH, nrows=5)
columns = list(probe.columns)
expected_columns = ["Unnamed: 0", "review_body", "label"]
if columns != expected_columns:
    raise ValueError(
        f"Unexpected CSV schema {columns!r}; expected exactly {expected_columns!r}."
    )
review_col = "review_body"
sentiment_col = "label"
label_names = {0: "Negative", 1: "Positive"}

missing_counts = pd.Series(0, index=columns, dtype="int64")
label_counts = Counter()
observed_label_values = set()
total_rows = 0
chunk_duplicate_rows = 0
chunk_duplicate_text = 0
chunk_count = 0
blank_review_count = 0
dtypes = probe.dtypes.astype(str).to_dict()

duplicate_db_fd, duplicate_db_path = tempfile.mkstemp(
    prefix="amazon_review_hashes_", suffix=".sqlite3"
)
os.close(duplicate_db_fd)
duplicate_db = sqlite3.connect(duplicate_db_path)
duplicate_db.execute(
    "CREATE TABLE review_hashes (digest BLOB PRIMARY KEY, occurrences INTEGER NOT NULL)"
)


def cleanup_duplicate_index():
    duplicate_db.close()
    if os.path.exists(duplicate_db_path):
        os.remove(duplicate_db_path)


atexit.register(cleanup_duplicate_index)

chunk_iterator = pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE, low_memory=False)
for chunk in chunk_iterator:
    chunk_count += 1
    total_rows += len(chunk)
    missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0)

    chunk_labels = set(chunk[sentiment_col].dropna().unique())
    unexpected_labels = chunk_labels.difference(label_names)
    if unexpected_labels:
        raise ValueError(f"Unexpected label values: {sorted(unexpected_labels)!r}.")
    if chunk[sentiment_col].isna().any():
        raise ValueError("The target label column contains missing values.")
    observed_label_values.update(chunk_labels)
    label_counts.update(
        {int(label): int(count) for label, count in chunk[sentiment_col].value_counts().items()}
    )

    chunk_duplicate_rows += int(chunk.duplicated().sum())
    chunk_duplicate_text += int(chunk[review_col].duplicated().sum())
    blank_review_count += int(
        (chunk[review_col].notna() & chunk[review_col].astype("string").str.strip().eq("")).sum()
    )

    review_hashes = (
        hashlib.sha256(value.encode("utf-8")).digest()
        for value in chunk[review_col].dropna().astype(str)
    )
    duplicate_db.executemany(
        "INSERT INTO review_hashes (digest, occurrences) VALUES (?, 1) "
        "ON CONFLICT(digest) DO UPDATE SET occurrences = occurrences + 1",
        ((digest,) for digest in review_hashes),
    )
    duplicate_db.commit()

if total_rows == 0:
    raise RuntimeError("The CSV contains no data rows.")
if observed_label_values != set(label_names):
    raise ValueError(
        f"Expected both binary label codes {sorted(label_names)!r}; "
        f"found {sorted(observed_label_values)!r}."
    )

global_duplicate_text_rows, global_duplicate_text_values = duplicate_db.execute(
    "SELECT COALESCE(SUM(occurrences - 1), 0), "
    "COALESCE(SUM(CASE WHEN occurrences > 1 THEN 1 ELSE 0 END), 0) "
    "FROM review_hashes"
).fetchone()
duplicate_db.close()
os.remove(duplicate_db_path)

# Save a random, reproducible detailed-analysis sample.
sample_fraction = min(1.0, SAMPLE_SIZE / total_rows)
sample_chunks = []
sample_rows = 0
for seed, chunk in enumerate(
    pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE, low_memory=False),
    start=1,
):
    if sample_rows >= SAMPLE_SIZE:
        break
    take = min(round(len(chunk) * sample_fraction), SAMPLE_SIZE - sample_rows)
    take = min(take, len(chunk))
    selected = chunk.sample(
        n=take,
        replace=False,
        random_state=RANDOM_STATE + seed,
    ) if take < len(chunk) else chunk
    sample_chunks.append(selected)
    sample_rows += len(selected)

sample = pd.concat(sample_chunks, ignore_index=True)
if len(sample) > SAMPLE_SIZE:
    sample = sample.iloc[:SAMPLE_SIZE].copy()
sample.to_csv(os.path.join(SAMPLE_DIR, "eda_sample.csv"), index=False)

missing_pct = (missing_counts / total_rows * 100).round(4)
dataset_info = pd.DataFrame({
    "Column": columns,
    "Data Type": [dtypes.get(c, "unknown") for c in columns],
    "Missing Count": [int(missing_counts[c]) for c in columns],
    "Missing %": [float(missing_pct[c]) for c in columns],
    "Example": [probe[c].iloc[0] if len(probe) and c in probe else None for c in columns],
})
dataset_info.to_csv(os.path.join(STAT_DIR, "dataset_info.csv"), index=False)

missing_values = pd.DataFrame({
    "Column": missing_counts.index,
    "Missing Count": missing_counts.values,
    "Missing %": missing_pct.values,
})
missing_values.to_csv(os.path.join(STAT_DIR, "missing_values.csv"), index=False)

duplicate_report = pd.DataFrame({
    "Metric": [
        "Chunk-local duplicate records",
        "Chunk-local duplicate review text",
        "Chunk-local duplicate record %",
        "Chunk-local duplicate text %",
        "Globally duplicated review-text rows beyond first",
        "Globally duplicated unique review texts",
        "Global duplicate review-text row %",
        "Global duplicate method",
    ],
    "Value": [
        chunk_duplicate_rows,
        chunk_duplicate_text,
        round(chunk_duplicate_rows / total_rows * 100, 4),
        round(chunk_duplicate_text / total_rows * 100, 4),
        int(global_duplicate_text_rows),
        int(global_duplicate_text_values),
        round(global_duplicate_text_rows / (total_rows - int(missing_counts[review_col])) * 100, 4),
        "SHA-256 hashes of exact UTF-8 review_body values; missing values excluded",
    ],
})
duplicate_report.to_csv(os.path.join(STAT_DIR, "duplicate_analysis.csv"), index=False)

# Visualize missing values.
plt.figure(figsize=(12, 6))
plt.bar(missing_values["Column"], missing_values["Missing %"], color="tomato")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Missing (%)")
plt.title("Missing Values by Column")
savefig("02_missing_values.png")

# The existing binary target uses 0 = Negative and 1 = Positive.
label_distribution = pd.DataFrame(
    [
        {"Label": label_names[code], "Label Code": code, "Count": label_counts[code]}
        for code in (0, 1)
    ]
)
if not label_distribution.empty:
    label_distribution["Percentage"] = (
        label_distribution["Count"] / label_distribution["Count"].sum() * 100
    ).round(4)
    label_distribution.to_csv(os.path.join(STAT_DIR, "sentiment_distribution.csv"), index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(label_distribution["Label"], label_distribution["Count"],
            color=["#d62728", "#2ca02c"])
    plt.ylabel("Reviews")
    plt.title("Binary Label Distribution")
    savefig("04_sentiment_distribution.png")

sample = sample.copy()
sample["sentiment"] = sample[sentiment_col].map(label_names)
if sample["sentiment"].isna().any():
    raise ValueError("The representative sample contains an unmapped target label.")
sample[["review_char_count", "review_word_count"]] = sample[review_col].apply(
    lambda value: pd.Series(text_stats(value))
)

sample.to_csv(os.path.join(SAMPLE_DIR, "processed_eda_sample.csv"), index=False)

length_stats = pd.DataFrame({
    "Metric": [
        "count", "mean", "median", "minimum", "maximum", "std",
        "25th percentile", "50th percentile", "75th percentile",
        "90th percentile", "95th percentile", "99th percentile",
    ],
    "Review Character Count": [
        int(sample["review_char_count"].count()),
        float(sample["review_char_count"].mean()),
        float(sample["review_char_count"].median()),
        int(sample["review_char_count"].min()),
        int(sample["review_char_count"].max()),
        float(sample["review_char_count"].std()),
        *[float(sample["review_char_count"].quantile(q)) for q in (0.25, 0.50, 0.75, 0.90, 0.95, 0.99)],
    ],
    "Review Word Count": [
        int(sample["review_word_count"].count()),
        float(sample["review_word_count"].mean()),
        float(sample["review_word_count"].median()),
        int(sample["review_word_count"].min()),
        int(sample["review_word_count"].max()),
        float(sample["review_word_count"].std()),
        *[float(sample["review_word_count"].quantile(q)) for q in (0.25, 0.50, 0.75, 0.90, 0.95, 0.99)],
    ],
})
length_stats.to_csv(os.path.join(STAT_DIR, "review_length_statistics.csv"), index=False)

plt.figure(figsize=(10, 5))
sample["review_word_count"].plot(kind="hist", bins=50, color="#4c78a8")
plt.xlabel("Review word count")
plt.ylabel("Frequency")
plt.title("Review Word Count Distribution")
savefig("05_review_length_distribution.png")

plt.figure(figsize=(10, 5))
sample.boxplot(column="review_word_count", by="sentiment")
plt.suptitle("")
plt.xlabel("Sentiment")
plt.ylabel("Review word count")
plt.title("Review Length by Sentiment")
savefig("07_sentiment_vs_review_length.png")

text = sample[review_col].fillna("").astype(str)
html_count = int(text.str.contains(r"<[^>]+>", regex=True).sum())
url_count = int(text.str.contains(r"https?://|www\.", regex=True, case=False).sum())
emoji_count = int(text.apply(lambda s: bool(re.search(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", s
))).sum())
numeric_only_count = int(text.str.fullmatch(r"\s*\d+(?:[\.,]\d+)*\s*", na=False).sum())
uppercase_count = int(text.apply(
    lambda s: len(re.findall(r"[A-Za-z]+", s)) > 0 and
    sum(1 for c in s if c.isalpha() and c.isupper()) / sum(1 for c in s if c.isalpha()) > 0.7
).sum())
special_count = int(text.str.contains(r"[#$%^&*_=+{}\\[\]|~]", regex=True).sum())
punct_count = int(text.str.contains(r"[!?]{3,}|[.]{3,}", regex=True).sum())
symbol_count = int(text.str.contains(r"[^\w\s.,!?;:'\"()/%+\-@#$&]", regex=True).sum())
empty_count = int(text.str.strip().eq("").sum())
very_short_count = int((sample["review_word_count"] < 3).sum())
very_long_count = int((sample["review_word_count"] > sample["review_word_count"].quantile(0.99)).sum())

text_quality = pd.DataFrame({
    "Check": [
        "Missing or empty reviews", "Very short reviews (<3 words)",
        "Very long reviews (>99th percentile)", "Numeric-only reviews",
        "Reviews containing URLs", "Reviews containing emojis",
        "Reviews containing special characters", "Repeated punctuation",
        "Excessive uppercase", "HTML-like content", "Unusual symbols",
    ],
    "Count": [
        empty_count, very_short_count, very_long_count, numeric_only_count,
        url_count, emoji_count, special_count, punct_count,
        uppercase_count, html_count, symbol_count,
    ],
})
text_quality["Percentage"] = (text_quality["Count"] / len(sample) * 100).round(4)
text_quality.to_csv(os.path.join(STAT_DIR, "text_quality.csv"), index=False)

stopwords = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "hers", "him", "his", "i", "in", "is", "it",
    "its", "me", "my", "not", "of", "on", "or", "our", "she", "so", "that", "the",
    "their", "them", "there", "they", "this", "to", "too", "us", "was", "we", "were",
    "what", "when", "where", "which", "who", "with", "would", "you", "your",
}


def tokenize(series):
    tokens = []
    for value in series.dropna().astype(str):
        tokens.extend(
            token for token in re.findall(r"[a-z]{2,}", html.unescape(value).lower())
            if token not in stopwords
        )
    return tokens


def top_ngram_rows():
    rows = []
    for sentiment in ["All", "Positive", "Negative"]:
        subset = sample if sentiment == "All" else sample[sample["sentiment"] == sentiment]
        tokens = tokenize(subset[review_col])
        for word, count in Counter(tokens).most_common(30):
            rows.append({"Sentiment": sentiment, "Word": word, "Count": count})
    return pd.DataFrame(rows)


top_words = top_ngram_rows()
top_words.to_csv(os.path.join(STAT_DIR, "top_words.csv"), index=False)

all_tokens = tokenize(sample[review_col])
top30_words = Counter(all_tokens).most_common(30)
plt.figure(figsize=(12, 7))
words, counts = zip(*top30_words) if top30_words else ([], [])
plt.barh(list(reversed(words)), list(reversed(counts)), color="#72b7b2")
plt.xlabel("Frequency")
plt.title("Top 30 Words")
savefig("08_top_words.png")


def bigrams(tokens):
    return Counter(zip(tokens, tokens[1:]))


bigram_rows = []
for sentiment in ["All", "Positive", "Negative"]:
    subset = sample if sentiment == "All" else sample[sample["sentiment"] == sentiment]
    tokens = tokenize(subset[review_col])
    for (word1, word2), count in bigrams(tokens).most_common(30):
        bigram_rows.append({
            "Sentiment": sentiment,
            "Bigram": f"{word1} {word2}",
            "Count": count,
        })
top_bigrams = pd.DataFrame(bigram_rows)
top_bigrams.to_csv(os.path.join(STAT_DIR, "top_bigrams.csv"), index=False)

top20_bigrams = top_bigrams[top_bigrams["Sentiment"] == "All"].head(20)
if not top20_bigrams.empty:
    plt.figure(figsize=(12, 7))
    plt.barh(
        top20_bigrams["Bigram"][::-1],
        top20_bigrams["Count"][::-1],
        color="#b279a2",
    )
    plt.xlabel("Frequency")
    plt.title("Top 20 Bigrams")
    savefig("09_top_bigrams.png")

# Binary target class balance.
sentiment_counts_full = pd.Series({
    label_names[0]: int(label_counts.get(0, 0)),
    label_names[1]: int(label_counts.get(1, 0)),
})
sentiment_percent = (sentiment_counts_full / sentiment_counts_full.sum() * 100).round(4)

plt.figure(figsize=(8, 5))
plt.bar(sentiment_percent.index, sentiment_percent.values, color=["#d62728", "#2ca02c"][:len(sentiment_percent)])
plt.ylabel("Percentage")
plt.title("Sentiment Class Balance")
savefig("06_class_imbalance.png")

# Representative reviews from the reproducible random sample.
representative_rows = []
for sentiment in ["Positive", "Negative"]:
    subset = sample[sample["sentiment"] == sentiment]
    for _, row in subset.head(5).iterrows():
        representative_rows.append({
            "Sentiment": sentiment,
            "Label": row[sentiment_col],
            "Review Text": str(row[review_col]),
        })
representative_reviews = pd.DataFrame(representative_rows)
representative_reviews.to_csv(os.path.join(STAT_DIR, "representative_reviews.csv"), index=False)

# Review-length sentiment summary.
length_by_sentiment = sample.groupby("sentiment").agg(
    Average_Words=("review_word_count", "mean"),
    Median_Words=("review_word_count", "median"),
    Average_Characters=("review_char_count", "mean"),
    Median_Characters=("review_char_count", "median"),
).round(2)
length_by_sentiment.to_csv(os.path.join(STAT_DIR, "length_by_sentiment.csv"))

majority_class = sentiment_counts_full.idxmax() if len(sentiment_counts_full) else "N/A"
minority_class = sentiment_counts_full.idxmin() if len(sentiment_counts_full) else "N/A"
imbalance_ratio = (
    sentiment_counts_full.max() / sentiment_counts_full.min()
    if len(sentiment_counts_full) and sentiment_counts_full.min() > 0 else None
)

data_quality_lines = [
    "==================================================",
    "DATA QUALITY REPORT",
    "==================================================",
    f"Dataset: {DATA_PATH}",
    f"Total Reviews: {total_rows}",
    f"Total Columns: {len(columns)}",
    "",
    "Schema:",
    *[f"- {column}: {dtypes.get(column, 'unknown')}" for column in columns],
    "",
    "Missing Values:",
    *[f"- {row['Column']}: {row['Missing Count']} ({row['Missing %']}%)"
      for _, row in missing_values.iterrows()],
    "",
    f"Blank/whitespace review_body values (excluding missing): {blank_review_count}",
    f"Missing or blank review_body values: {int(missing_counts[review_col]) + blank_review_count}",
    f"Observed label codes: {sorted(observed_label_values)}",
    "Label mapping: 0 = Negative; 1 = Positive",
    f"Duplicate Records (chunk-local): {chunk_duplicate_rows}",
    f"Duplicate Review Text (chunk-local): {chunk_duplicate_text}",
    f"Globally duplicated review-text rows beyond first: {int(global_duplicate_text_rows)}",
    f"Globally duplicated unique review texts: {int(global_duplicate_text_values)}",
    "Global review-text duplicates use SHA-256 hashes of exact UTF-8 text; missing values excluded.",
    "",
    f"Positive Reviews: {int(label_counts.get(1, 0))}",
    f"Negative Reviews: {int(label_counts.get(0, 0))}",
    f"Positive %: {float(sentiment_percent.get('Positive', 0.0))}",
    f"Negative %: {float(sentiment_percent.get('Negative', 0.0))}",
    "",
    f"Average Review Words: {round(float(sample['review_word_count'].mean()), 2)}",
    f"Median Review Words: {round(float(sample['review_word_count'].median()), 2)}",
    f"Review Character 99th percentile: {round(float(sample['review_char_count'].quantile(0.99)), 2)}",
    f"Majority sentiment class: {majority_class}",
    f"Minority sentiment class: {minority_class}",
    f"Class imbalance ratio: {round(imbalance_ratio, 4) if imbalance_ratio is not None else 'N/A'}",
    "",
    "Possible Data Quality Issues:",
    f"- {empty_count} empty reviews in the 100k sample",
    f"- {very_short_count} very short reviews in the sample",
    f"- {very_long_count} reviews above the 99th-percentile word count",
    f"- The source index column ({columns[0]}) is retained in raw sample exports for provenance only; exclude it from model features.",
    "",
    "Possible Leakage:",
    "- sentiment/label: use only as the target variable.",
    "- Any derived sentiment column must not be used as an input feature.",
    "- Row index and duplicate metadata must not be model features.",
    "",
    "ML Recommendations:",
    "- Use stratified train/test splitting.",
    "- Use review_body as the only text feature and label as the existing binary target.",
    "- Evaluate accuracy, macro-F1, weighted-F1, precision, recall, and PR-AUC.",
    "- Consider class weights if the binary classes are materially imbalanced.",
    "- Remove only true data-quality artifacts after defining a documented preprocessing policy.",
]

quality_report = pd.DataFrame({
    "Metric": [
        "Dataset", "Total Reviews", "Total Columns", "Positive Reviews",
        "Negative Reviews", "Positive %", "Negative %", "Observed Label Codes",
        "Missing review_body", "Blank/whitespace review_body",
        "Globally duplicated review-text rows beyond first", "Average Review Words",
        "Median Review Words", "Majority Class", "Minority Class",
        "Imbalance Ratio", "Duplicate Records (chunk-local)",
    ],
    "Value": [
        DATA_PATH, total_rows, len(columns), int(label_counts.get(1, 0)),
        int(label_counts.get(0, 0)), float(sentiment_percent.get("Positive", 0.0)),
        float(sentiment_percent.get("Negative", 0.0)), sorted(observed_label_values),
        int(missing_counts[review_col]), blank_review_count,
        int(global_duplicate_text_rows),
        round(float(sample["review_word_count"].mean()), 2),
        round(float(sample["review_word_count"].median()), 2),
        majority_class, minority_class,
        round(imbalance_ratio, 4) if imbalance_ratio is not None else None,
        chunk_duplicate_rows,
    ],
})
quality_report.to_csv(os.path.join(STAT_DIR, "data_quality_report.csv"), index=False)

report_path = os.path.join(REPORT_DIR, "EDA_Report.txt")
with open(report_path, "w", encoding="utf-8") as handle:
    handle.write("\n".join(data_quality_lines))

END_TIME = datetime.now()
log_lines = [
    f"Start time: {START_TIME.isoformat()}",
    f"End time: {END_TIME.isoformat()}",
    f"Dataset path: {DATA_PATH}",
    f"Chunk size: {CHUNK_SIZE}",
    f"Requested sample size: {SAMPLE_SIZE}",
    f"Actual sample size: {len(sample)}",
    f"Number of rows processed: {total_rows}",
    f"Number of chunks processed: {chunk_count}",
    f"Random state: {RANDOM_STATE}",
    f"Output directory: {OUTPUT_DIR}",
    f"Review text column: {review_col}",
    f"Sentiment/label column: {sentiment_col}",
    "Label mapping: 0 = Negative; 1 = Positive",
    f"Observed label codes: {sorted(observed_label_values)}",
    f"Index column excluded from model features: {columns[0]}",
    f"Global duplicate rows beyond first: {int(global_duplicate_text_rows)}",
    f"Missing review_body values: {int(missing_counts[review_col])}",
    f"Blank/whitespace review_body values: {blank_review_count}",
    f"Warnings: {'; '.join(warnings) if warnings else 'None'}",
    f"Errors: {'; '.join(errors) if errors else 'None'}",
    "Completion status: COMPLETED",
]
with open(os.path.join(LOG_DIR, "EDA_execution_log.txt"), "w", encoding="utf-8") as handle:
    handle.write("\n".join(log_lines))

print(
    f"EDA completed: {total_rows} rows, {len(columns)} columns, "
    f"{len(sample)}-row sample."
)
