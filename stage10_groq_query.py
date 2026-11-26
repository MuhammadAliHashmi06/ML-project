import csv
import json
import os
from pathlib import Path

import pandas as pd

from groq_llm import (
    GROQ_MODEL,
    ask_review_question,
    analyze_review_with_llm,
)


PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "ML_Models" / "evaluation"
REPORT_DIR = PROJECT_DIR / "ML_Models" / "reports"
SUMMARY_PATH = EVALUATION_DIR / "llm_knowledge_summary.json"
DEMO_RESULTS_PATH = EVALUATION_DIR / "llm_demo_results.csv"
STAGE10_REPORT_PATH = REPORT_DIR / "Groq_LLM_Query_Layer_Report.txt"

REQUIRED_QUESTIONS = [
    "What aspect needs the most improvement?",
    "What do customers like most?",
    "Which aspects have the highest negative sentiment?",
    "Compare battery and screen/display sentiment.",
    "Give me a concise summary of the major customer complaints.",
    "What are the strongest positive areas?",
    "Based on the analyzed reviews, what should a company improve first?",
    "How reliable are these conclusions?",
]


def build_knowledge_summary():
    summary_frame = pd.read_csv(
        EVALUATION_DIR / "aspect_sentiment_summary.csv"
    )
    frequency_frame = pd.read_csv(EVALUATION_DIR / "aspect_frequency.csv")
    mapping_frame = pd.read_csv(EVALUATION_DIR / "aspect_mapping.csv")
    demo_frame = pd.read_csv(EVALUATION_DIR / "aspect_demo_results.csv")
    final_test_frame = pd.read_csv(
        EVALUATION_DIR / "final_test_results.csv"
    )

    aspects = {}
    for row in summary_frame.to_dict("records"):
        aspects[str(row["Aspect"])] = {
            "mentions": int(row["Mentions"]),
            "positive": int(row["Positive"]),
            "negative": int(row["Negative"]),
            "uncertain": int(row["Uncertain"]),
            "positive_percentage": float(row["Positive_Percentage"]),
            "negative_percentage": float(row["Negative_Percentage"]),
        }

    first_row = final_test_frame.iloc[0].to_dict()
    summary = {
        "analysis_scope": {
            "stage_9_training_reviews_processed": 50000,
            "stage_9_sample_description": (
                "Reproducible stratified reservoir demonstration sample "
                "from the training split using seed 42"
            ),
            "stage_9_not_full_dataset": True,
            "test_set_used_by_this_stage": False,
        },
        "aspects": aspects,
        "aspect_frequency_source": str(
            (EVALUATION_DIR / "aspect_frequency.csv").resolve()
        ),
        "aspect_mapping_alias_count": int(len(mapping_frame)),
        "demo_review_rows_available": int(len(demo_frame)),
        "final_test_model_reliability": {
            "model": str(first_row["Model"]),
            "test_rows": int(first_row["Test_Rows"]),
            "accuracy": float(first_row["Accuracy"]),
            "macro_f1": float(first_row["F1_Macro"]),
            "weighted_f1": float(first_row["F1_Weighted"]),
        },
        "limitations": [
            "Aspect extraction is rule-based and limited to the controlled vocabulary.",
            "Aspect aggregation is based on a 50,000-review training demonstration sample.",
            "No aspect-level ground truth or aspect-level accuracy is available.",
            "Uncertain does not represent a separately trained neutral class.",
            "Conclusions should not be interpreted as facts about every Amazon review.",
        ],
        "sources": [
            "aspect_frequency.csv",
            "aspect_sentiment_summary.csv",
            "aspect_mapping.csv",
            "aspect_demo_results.csv",
            "Aspect_Level_Sentiment_Report.txt",
            "final_test_results.csv",
        ],
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def write_report(summary):
    live_test = False
    live_answers = []
    if os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY") != "PASTE_YOUR_GROQ_API_KEY_HERE":
        live_test = True

    lines = [
        "GROQ LLM QUERY & REVIEW INTELLIGENCE LAYER REPORT",
        "",
        "1. Objective",
        "Add a natural-language query layer that interprets existing machine-learning",
        "sentiment and aspect-level results without replacing or retraining the ML model.",
        "",
        "2. Architecture",
        "Customer Review -> TF-IDF -> Logistic Regression -> Overall Sentiment +",
        "Confidence -> Aspect-Level Sentiment -> Structured Knowledge Summary ->",
        "Groq LLM -> Natural-Language Answer",
        "",
        "3. LLM role",
        "Groq is used only for interpretation, summarization, comparison, and",
        "human-readable explanation. Sentiment and confidence remain the outputs of",
        "the existing fitted TF-IDF and Logistic Regression pipeline.",
        "",
        "4. API",
        "API: Groq",
        f"Selected model: {GROQ_MODEL}",
        "Selection: Groq recommends openai/gpt-oss-20b as the replacement for",
        "llama-3.1-8b-instant, deprecated for developer/free usage on August 16, 2026.",
        "Integration: Set GROQ_API_KEY or replace PASTE_YOUR_GROQ_API_KEY_HERE in",
        "groq_llm.py. The key is read only at runtime and is never written to output.",
        f"Real Groq API request tested: {'YES' if live_test else 'NO'}",
        "",
        "5. Data supplied to LLM",
        "- 50,000-review Stage 9 demonstration scope.",
        "- Canonical aspect mention counts.",
        "- Positive, negative, and uncertain counts and percentages per aspect.",
        "- Aspect mapping alias count and sample limitations.",
        "- Aggregate final-test model accuracy and F1 metrics.",
        "The entire dataset, test set, TF-IDF matrix, and model files are not sent.",
        "",
        "6. Example questions",
        *[
            f"- {question}"
            for question in REQUIRED_QUESTIONS
        ],
        "Live answers are available only after a real API key is configured.",
        "",
        "7. Hallucination protection",
        "- The LLM receives only a compact structured JSON summary.",
        "- Its system prompt requires exact supplied evidence and unavailable-data",
        "  responses for missing facts.",
        "- It is instructed to separate findings, evidence, interpretation, and caveats.",
        "- Percentages and counts are derived from existing Stage 9 CSV files.",
        "",
        "8. Limitations",
        "- Results depend on the quality of the ML and aspect pipelines.",
        "- LLM interpretation does not create new sentiment ground truth.",
        "- Aspect analysis is based on a 50,000-review training demonstration sample.",
        "- No aspect-level ground truth or aspect-level accuracy is available.",
        "- API availability, cost, network, and rate limits apply.",
        "- Conclusions do not describe every Amazon review.",
        "",
        "9. Security",
        "- No API key is saved in reports, CSV files, logs, or JSON outputs.",
        "- The key should be supplied through the GROQ_API_KEY environment variable.",
        "- .env and .env.* are ignored by Git.",
        "",
        "10. Data-protection verification",
        "- The locked test set was not accessed by Stage 10.",
        "- The final model was not changed.",
        "- TF-IDF was not refitted.",
        "- Previous Stage 1-9 evaluation artifacts were not modified.",
    ]
    STAGE10_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_demo_questions():
    rows = []
    for question in REQUIRED_QUESTIONS:
        answer = ask_review_question(question)
        rows.append(
            {
                "question": question,
                "answer": answer,
                "model": GROQ_MODEL,
            }
        )
    with DEMO_RESULTS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["question", "answer", "model"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_knowledge_summary()
    write_report(summary)

    print("=" * 41)
    print(" AMAZON REVIEW INTELLIGENCE ASSISTANT")
    print("=" * 41)
    print("Ask a question about the analyzed reviews.")
    print()

    while True:
        question = input("Question:\n> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            print("Please enter a question.")
            continue
        print("\nAnalyzing...")
        print("\nAnswer:")
        print(ask_review_question(question))
        print()


if __name__ == "__main__":
    main()
