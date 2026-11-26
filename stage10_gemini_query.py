import csv
import importlib.metadata
import os
from pathlib import Path

from gemini_llm import (
    GEMINI_MODEL,
    _get_gemini_api_key,
    ask_review_question,
    ask_review_question_with_status,
)


PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "ML_Models" / "evaluation"
REPORT_DIR = PROJECT_DIR / "ML_Models" / "reports"
DEMO_RESULTS_PATH = EVALUATION_DIR / "gemini_demo_results.csv"
STAGE10_REPORT_PATH = REPORT_DIR / "Gemini_LLM_Query_Layer_Report.txt"
SUMMARY_PATH = EVALUATION_DIR / "llm_knowledge_summary.json"

REQUIRED_QUESTIONS = [
    "What aspect needs the most improvement?",
    "What do customers like most?",
    "Which aspects have the highest negative sentiment?",
    "How are customers feeling about the battery?",
    "How are customers feeling about the screen/display?",
    "What are the main strengths of the products?",
    "What are the main weaknesses of the products?",
    "Give an overall summary of customer sentiment.",
]


def get_sdk_version() -> str:
    try:
        return importlib.metadata.version("google-genai")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def run_demo_questions():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    successful = 0

    for question in REQUIRED_QUESTIONS:
        answer, status = ask_review_question_with_status(question)
        if status == "success":
            successful += 1
        rows.append(
            {
                "question": question,
                "answer": answer,
                "model": GEMINI_MODEL,
                "status": status,
            }
        )

    with DEMO_RESULTS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["question", "answer", "model", "status"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows, successful


def write_report(rows, successful):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    key_detected = bool(_get_gemini_api_key())
    failed = len(rows) - successful

    lines = [
        "GEMINI LLM QUERY & REVIEW INTELLIGENCE LAYER REPORT",
        "",
        "1. Stage 10 purpose",
        "Provide a natural-language query layer over existing Stage 9 structured",
        "review intelligence without replacing or retraining the ML sentiment pipeline.",
        "",
        "2. Architecture",
        "Customer Review -> TF-IDF -> Logistic Regression -> Overall Sentiment +",
        "Confidence -> Aspect-Level Sentiment -> Structured Review Intelligence ->",
        "Gemini Query Layer -> Natural-Language Answer",
        "",
        "3. Gemini role",
        "Gemini is used only for interpretation, summarization, comparison, and",
        "human-readable explanation. Gemini does not perform sentiment classification",
        "or aspect analysis. The ML model remains responsible for those results.",
        "",
        "4. Gemini API configuration",
        "Gemini SDK: google-genai",
        f"Gemini SDK version: {get_sdk_version()}",
        f"Selected model: {GEMINI_MODEL}",
        f"GEMINI_API_KEY detected: {'True' if key_detected else 'False'}",
        f"Real Gemini API request tested: {'YES' if successful else 'NO'}",
        "",
        "5. Knowledge source",
        f"Knowledge summary used: {SUMMARY_PATH}",
        "The compact summary contains Stage 9 aspect counts and percentages plus",
        "aggregate final-test model reliability information.",
        "The complete dataset, test set, TF-IDF matrix, and model files are not sent.",
        "",
        "6. Questions tested",
        *[f"- {question}" for question in REQUIRED_QUESTIONS],
        "",
        f"Questions successfully answered: {successful}",
        f"Questions failed or unavailable: {failed}",
        "",
        "7. Brief query results",
    ]
    for row in rows:
        answer = " ".join(row["answer"].split())
        if len(answer) > 500:
            answer = answer[:497] + "..."
        lines.append(f"- [{row['status']}] {row['question']} -> {answer}")

    lines.extend(
        [
            "",
            "8. Limitations",
            "- Results depend on the existing ML and rule-based aspect pipelines.",
            "- Gemini does not create new sentiment or aspect ground truth.",
            "- Aspect extraction is controlled by a fixed vocabulary.",
            "- Stage 9 aggregation is based on a 50,000-review training demonstration sample.",
            "- No aspect-level ground truth or aspect-level accuracy is available.",
            "- Gemini/API availability, cost, network, and rate limits apply.",
            "",
            "9. Hallucination and data protection",
            "- Gemini receives only a compact structured JSON knowledge summary.",
            "- Prompt instructions require supplied numerical evidence and unavailable-data",
            "  responses when evidence is missing.",
            "- Gemini must not claim to have analyzed the original dataset directly.",
            "- The API key is read only from GEMINI_API_KEY and is never written to reports",
            "  or result CSV files.",
            "- The real .env file is ignored by .gitignore.",
            "",
            "10. Completed ML stage protection",
            "- The original 14M-row dataset was not modified.",
            "- The locked test set was not modified or accessed unnecessarily.",
            "- The trained Logistic Regression model was not modified.",
            "- TF-IDF artifacts and Stage 8/9 artifacts were not modified.",
            "- No model training or tuning was rerun.",
        ]
    )
    STAGE10_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows, successful = run_demo_questions()
    write_report(rows, successful)

    print("=" * 41)
    print(" AMAZON REVIEW INTELLIGENCE ASSISTANT")
    print("=" * 41)
    print("ML Sentiment Model + Aspect Analysis + Gemini")
    print()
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
