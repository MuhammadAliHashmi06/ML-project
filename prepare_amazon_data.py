import os
import csv
import hashlib
import sqlite3
import tempfile
import shutil
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


DATA_PATH = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject\archive\Massive Amazon Reviews Collection (14M Lines) for NLP Projects.csv"
PROJECT_DIR = r"C:\Users\Muhammad Ali Hashmi\Desktop\nEW ml PROject"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "ML_Preparation")
STAT_DIR = os.path.join(OUTPUT_DIR, "statistics")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
CHUNK_SIZE = 100_000
RANDOM_STATE = 42


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_for_hash(digest):
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def percentage(count, total):
    return (100.0 * count / total) if total else 0.0


def ensure_directories():
    for directory in (STAT_DIR, REPORT_DIR, LOG_DIR):
        os.makedirs(directory, exist_ok=True)


def main():
    start_time = datetime.now()
    ensure_directories()
    log_lines = [
        f"Start time: {start_time.isoformat()}",
        f"Dataset path: {DATA_PATH}",
        f"Chunk size: {CHUNK_SIZE}",
    ]
    errors = []
    warnings = []

    original_sha_before = sha256_file(DATA_PATH)
    log_lines.append(f"Original CSV SHA-256 before: {original_sha_before}")

    temp_fd, temp_db_path = tempfile.mkstemp(
        prefix="amazon_ml_groups_", suffix=".sqlite3"
    )
    os.close(temp_fd)
    db = sqlite3.connect(temp_db_path)
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute(
        """
        CREATE TABLE review_groups (
            digest BLOB PRIMARY KEY,
            occurrences INTEGER NOT NULL,
            negative_count INTEGER NOT NULL,
            positive_count INTEGER NOT NULL,
            split TEXT NOT NULL
        )
        """
    )

    probe = pd.read_csv(DATA_PATH, nrows=5, low_memory=False)
    expected_columns = ["Unnamed: 0", "review_body", "label"]
    if list(probe.columns) != expected_columns:
        raise ValueError(
            f"Unexpected CSV schema {list(probe.columns)!r}; "
            f"expected exactly {expected_columns!r}"
        )

    original_rows = 0
    missing_rows = 0
    label_counts = {0: 0, 1: 0}

    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE, low_memory=False),
            start=1,
        ):
            original_rows += len(chunk)
            missing_rows += int(chunk["review_body"].isna().sum())

            unexpected = set(chunk["label"].dropna().unique()).difference({0, 1})
            if unexpected:
                raise ValueError(f"Unexpected label values: {sorted(unexpected)!r}")
            if chunk["label"].isna().any():
                raise ValueError("The target label column contains missing values.")

            valid = chunk.loc[
                chunk["review_body"].notna()
                & chunk["label"].isin([0, 1])
            ].copy()
            if valid.empty:
                continue

            vc = valid["label"].value_counts()
            label_counts[0] += int(vc.get(0, 0))
            label_counts[1] += int(vc.get(1, 0))

            # Aggregate repeated values within the chunk before SQLite updates.
            valid["_digest"] = [
                hashlib.sha256(str(text).encode("utf-8")).digest()
                for text in valid["review_body"]
            ]
            aggregate = (
                valid.groupby("_digest", sort=False)["label"]
                .value_counts()
                .unstack(fill_value=0)
            )
            if 0 not in aggregate.columns:
                aggregate[0] = 0
            if 1 not in aggregate.columns:
                aggregate[1] = 0
            aggregate["_occ"] = aggregate[0].astype("int64") + aggregate[1].astype("int64")

            rows = [
                (
                    digest,
                    int(row["_occ"]),
                    int(row[0]),
                    int(row[1]),
                    split_for_hash(digest),
                )
                for digest, row in aggregate.iterrows()
            ]
            db.executemany(
                """
                INSERT INTO review_groups
                    (digest, occurrences, negative_count, positive_count, split)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(digest) DO UPDATE SET
                    occurrences = occurrences + excluded.occurrences,
                    negative_count = negative_count + excluded.negative_count,
                    positive_count = positive_count + excluded.positive_count
                """,
                rows,
            )
            db.commit()

            if chunk_number % 25 == 0:
                print(f"Indexed {chunk_number} chunks ({original_rows:,} rows)", flush=True)
    finally:
        db.commit()

    retained_rows = original_rows - missing_rows

    stats = db.execute(
        """
        SELECT
            COUNT(*) AS unique_texts,
            COALESCE(SUM(CASE WHEN occurrences > 1 THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN occurrences > 1 THEN occurrences - 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN occurrences > 1
                AND negative_count > 0 AND positive_count > 0 THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN occurrences > 1
                AND negative_count > 0 AND positive_count > 0 THEN occurrences ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN occurrences > 1
                AND (negative_count = 0 OR positive_count = 0) THEN 1 ELSE 0 END), 0)
        FROM review_groups
        """
    ).fetchone()
    unique_texts, repeated_texts, duplicate_rows, conflict_groups, conflict_rows, consistent_groups = stats

    conflict_data = {}
    for digest, negative_count, positive_count, occurrences in db.execute(
        """
        SELECT digest, negative_count, positive_count, occurrences
        FROM review_groups
        WHERE negative_count > 0 AND positive_count > 0
        """
    ):
        labels_found = []
        if negative_count:
            labels_found.append("0")
        if positive_count:
            labels_found.append("1")
        conflict_data[digest] = (
            ",".join(labels_found),
            occurrences,
            negative_count,
            positive_count,
        )

    conflict_csv_path = os.path.join(STAT_DIR, "conflicting_duplicate_reviews.csv")
    conflict_writer = open(conflict_csv_path, "w", newline="", encoding="utf-8")
    conflict_csv = csv.writer(conflict_writer)
    conflict_csv.writerow(
        ["Review Text", "Labels Found", "Number of Occurrences",
         "Negative Count", "Positive Count", "SHA-256"]
    )

    split_counts = {
        "train": {0: 0, 1: 0, "rows": 0, "groups": 0},
        "validation": {0: 0, 1: 0, "rows": 0, "groups": 0},
        "test": {0: 0, 1: 0, "rows": 0, "groups": 0},
    }
    for split_name, group_count in db.execute(
        "SELECT split, COUNT(*) FROM review_groups GROUP BY split"
    ):
        split_counts[split_name]["groups"] = int(group_count)

    train_writer = None
    validation_writer = None
    test_writer = None
    arrow_schema = pa.schema([
        pa.field("review_body", pa.string()),
        pa.field("label", pa.int8()),
    ])

    train_path = os.path.join(OUTPUT_DIR, "train.parquet")
    validation_path = os.path.join(OUTPUT_DIR, "validation.parquet")
    test_path = os.path.join(OUTPUT_DIR, "test.parquet")
    for path in (train_path, validation_path, test_path):
        if os.path.exists(path):
            os.remove(path)

    train_writer = pq.ParquetWriter(train_path, arrow_schema)
    validation_writer = pq.ParquetWriter(validation_path, arrow_schema)
    test_writer = pq.ParquetWriter(test_path, arrow_schema)

    conflict_examples_saved = 0
    written_split_hashes = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE, low_memory=False),
            start=1,
        ):
            valid = chunk.loc[chunk["review_body"].notna(), ["review_body", "label"]].copy()
            if valid.empty:
                continue

            digests = [
                hashlib.sha256(str(text).encode("utf-8")).digest()
                for text in valid["review_body"]
            ]
            splits = [split_for_hash(digest) for digest in digests]
            valid["_split"] = splits
            valid["_digest"] = digests

            for split_name in ("train", "validation", "test"):
                part = valid.loc[valid["_split"] == split_name, ["review_body", "label"]]
                if part.empty:
                    continue
                table = pa.Table.from_pandas(part, schema=arrow_schema, preserve_index=False)
                if split_name == "train":
                    train_writer.write_table(table)
                elif split_name == "validation":
                    validation_writer.write_table(table)
                else:
                    test_writer.write_table(table)

                split_counts[split_name]["rows"] += len(part)
                counts = part["label"].value_counts()
                split_counts[split_name][0] += int(counts.get(0, 0))
                split_counts[split_name][1] += int(counts.get(1, 0))

            if conflict_examples_saved < 1000:
                for text, digest in zip(valid["review_body"], valid["_digest"]):
                    if digest in conflict_data and conflict_examples_saved < 1000:
                        labels_found, occurrences, negative_count, positive_count = conflict_data[digest]
                        conflict_csv.writerow([
                            str(text),
                            labels_found,
                            occurrences,
                            negative_count,
                            positive_count,
                            digest.hex(),
                        ])
                        conflict_examples_saved += 1
                        del conflict_data[digest]
                        if conflict_examples_saved >= 1000:
                            break

            if chunk_number % 25 == 0:
                print(f"Wrote {chunk_number} chunks", flush=True)
    finally:
        conflict_writer.close()
        train_writer.close()
        validation_writer.close()
        test_writer.close()

    train_validation_overlap = db.execute(
        """
        SELECT COUNT(*) FROM
          (SELECT digest FROM review_groups WHERE split='train'
           INTERSECT
           SELECT digest FROM review_groups WHERE split='validation')
        """
    ).fetchone()[0]
    train_test_overlap = db.execute(
        """
        SELECT COUNT(*) FROM
          (SELECT digest FROM review_groups WHERE split='train'
           INTERSECT
           SELECT digest FROM review_groups WHERE split='test')
        """
    ).fetchone()[0]
    validation_test_overlap = db.execute(
        """
        SELECT COUNT(*) FROM
          (SELECT digest FROM review_groups WHERE split='validation'
           INTERSECT
           SELECT digest FROM review_groups WHERE split='test')
        """
    ).fetchone()[0]

    split_statistics = []
    for split_name in ("Train", "Validation", "Test"):
        key = split_name.lower()
        counts = split_counts[key]
        split_statistics.append({
            "Split": split_name,
            "Total Rows": counts["rows"],
            "Negative Count": counts[0],
            "Positive Count": counts[1],
            "Negative Percentage": round(percentage(counts[0], counts["rows"]), 4),
            "Positive Percentage": round(percentage(counts[1], counts["rows"]), 4),
            "Unique Review Groups": counts["groups"],
        })
    split_statistics_path = os.path.join(STAT_DIR, "split_statistics.csv")
    pd.DataFrame(split_statistics).to_csv(split_statistics_path, index=False)

    leakage_statistics = pd.DataFrame([
        {"Metric": "Train-Validation Overlap", "Overlap Count": train_validation_overlap},
        {"Metric": "Train-Test Overlap", "Overlap Count": train_test_overlap},
        {"Metric": "Validation-Test Overlap", "Overlap Count": validation_test_overlap},
    ])
    leakage_path = os.path.join(STAT_DIR, "leakage_check.csv")
    leakage_statistics.to_csv(leakage_path, index=False)

    duplicate_statistics = pd.DataFrame([{
        "Total Reviews": original_rows,
        "Missing Reviews": missing_rows,
        "Unique Review Texts": unique_texts,
        "Repeated Review Texts": repeated_texts,
        "Duplicate Rows": duplicate_rows,
        "Consistent Duplicate Groups": consistent_groups,
        "Conflicting Duplicate Groups": conflict_groups,
        "Rows in Conflicting Groups": conflict_rows,
    }])
    duplicate_path = os.path.join(STAT_DIR, "duplicate_analysis.csv")
    duplicate_statistics.to_csv(duplicate_path, index=False)

    original_sha_after = sha256_file(DATA_PATH)
    source_modified = original_sha_before != original_sha_after

    # Final validation is performed against split Parquet files.
    split_validation = {}
    for split_name, path in (
        ("train", train_path),
        ("validation", validation_path),
        ("test", test_path),
    ):
        frame = pq.read_table(
            path,
            columns=["review_body", "label"],
        ).to_pandas()
        split_validation[split_name] = {
            "rows": len(frame),
            "missing": int(frame["review_body"].isna().sum()),
            "labels": set(frame["label"].unique()),
        }
        del frame

    for split_name, details in split_validation.items():
        if details["missing"]:
            raise RuntimeError(f"{split_name} split contains missing review text")
        if details["labels"].difference({0, 1}):
            raise RuntimeError(f"{split_name} split contains unexpected labels")

    if (
        train_validation_overlap
        or train_test_overlap
        or validation_test_overlap
    ):
        raise RuntimeError("Leakage verification failed")
    if source_modified:
        raise RuntimeError("The original CSV changed during execution")

    report_path = os.path.join(REPORT_DIR, "Data_Preparation_Report.txt")
    end_time = datetime.now()
    report_lines = [
        "DATA PREPARATION REPORT",
        "=======================",
        "",
        "Dataset",
        f"- Dataset: {DATA_PATH}",
        f"- Original dataset size: {original_rows}",
        f"- Rows removed due to missing review text: {missing_rows}",
        f"- Rows retained: {retained_rows}",
        "",
        "Duplicate Analysis",
        f"- Unique review texts: {unique_texts}",
        f"- Repeated review texts: {repeated_texts}",
        f"- Duplicate rows beyond first: {duplicate_rows}",
        f"- Consistently labeled duplicate groups: {consistent_groups}",
        f"- Conflicting-label duplicate groups: {conflict_groups}",
        f"- Rows in conflicting duplicate groups: {conflict_rows}",
        "- Duplicates were not deleted. Every exact SHA-256 review-text group was assigned to one split.",
        "- Conflicting groups remain in the data and are assigned wholly to one deterministic split.",
        "- Conflict resolution was not applied to labels; the original label values were preserved.",
        "",
        "Split",
    ]
    for row in split_statistics:
        report_lines.append(
            f"- {row['Split']}: {row['Total Rows']} rows; "
            f"{row['Negative Count']} negative ({row['Negative Percentage']}%); "
            f"{row['Positive Count']} positive ({row['Positive Percentage']}%); "
            f"{row['Unique Review Groups']} unique groups"
        )
    report_lines.extend([
        "",
        "Leakage Verification",
        f"- Train/validation overlap: {train_validation_overlap}",
        f"- Train/test overlap: {train_test_overlap}",
        f"- Validation/test overlap: {validation_test_overlap}",
        "",
        "Modeling Columns",
        "- Feature: review_body",
        "- Target: label",
        "- Excluded provenance column: Unnamed: 0",
        "",
        "Final Recommendation",
        "- The resulting split is safe for model training with respect to identical review text leakage.",
        "- The original CSV was not modified.",
        "",
    ])
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines))

    log_lines.extend([
        f"End time: {end_time.isoformat()}",
        f"Number of rows processed: {original_rows}",
        f"Missing rows: {missing_rows}",
        f"Retained rows: {retained_rows}",
        f"Unique review texts: {unique_texts}",
        f"Repeated review texts: {repeated_texts}",
        f"Duplicate rows: {duplicate_rows}",
        f"Conflicting-label groups: {conflict_groups}",
        f"Rows in conflicting groups: {conflict_rows}",
        f"Train rows: {split_counts['train']['rows']}",
        f"Validation rows: {split_counts['validation']['rows']}",
        f"Test rows: {split_counts['test']['rows']}",
        f"Train/validation overlap: {train_validation_overlap}",
        f"Train/test overlap: {train_test_overlap}",
        f"Validation/test overlap: {validation_test_overlap}",
        f"Original CSV SHA-256 after: {original_sha_after}",
        f"Original CSV modified: {'YES' if source_modified else 'NO'}",
        f"Train output: {train_path}",
        f"Validation output: {validation_path}",
        f"Test output: {test_path}",
        f"Split statistics: {split_statistics_path}",
        f"Leakage statistics: {leakage_path}",
        f"Duplicate statistics: {duplicate_path}",
        f"Conflict examples: {conflict_csv_path}",
        f"Report: {report_path}",
        "Warnings: " + ("; ".join(warnings) if warnings else "None"),
        "Errors: " + ("; ".join(errors) if errors else "None"),
        "Completion status: COMPLETED",
    ])
    log_path = os.path.join(LOG_DIR, "data_preparation_log.txt")
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(log_lines))

    db.close()
    if os.path.exists(temp_db_path):
        os.remove(temp_db_path)

    print("DATA PREPARATION COMPLETED")
    print(pd.DataFrame(split_statistics).to_string(index=False))
    print("Leakage:", train_validation_overlap, train_test_overlap, validation_test_overlap)


if __name__ == "__main__":
    main()
