import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


PROJECT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_SUMMARY_PATH = (
    PROJECT_DIR / "ML_Models" / "evaluation" / "llm_knowledge_summary.json"
)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def _get_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        return api_key

    env_path = PROJECT_DIR / ".env"
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "GEMINI_API_KEY":
                value = value.strip().strip('"').strip("'")
                if value and "your_gemini_api_key_here" not in value:
                    return value
    return ""


GEMINI_API_KEY = _get_gemini_api_key()

SYSTEM_PROMPT = """
You are an intelligent review-analysis assistant.

The supplied information comes from a machine-learning project. The project's
trained TF-IDF and Logistic Regression pipeline produced the sentiment results,
and the existing rule-based aspect pipeline produced the aspect results.
Gemini is only interpreting and summarizing these supplied structured results.

Do not invent statistics, review counts, percentages, aspects, sentiment values,
product names, or customer complaints. Do not claim that you analyzed the
original 14.2M-row dataset directly. Numerical claims must come only from the
supplied structured summary. If the summary does not contain enough information,
clearly say that the information is unavailable.

Keep answers concise and useful. Separate findings from evidence and caveats
where useful. Conclusions describe the analyzed demonstration scope, not every
Amazon review.
""".strip()


def load_knowledge_summary() -> Dict[str, Any]:
    with KNOWLEDGE_SUMMARY_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _missing_key_message() -> str:
    return "Gemini API key is missing. Set GEMINI_API_KEY in the environment."


def _api_error_message(exc: Exception) -> str:
    error_name = type(exc).__name__
    status_code = getattr(exc, "code", None)
    if status_code is None:
        status_code = getattr(exc, "status_code", None)
    status = getattr(exc, "status", None)
    safe_message = getattr(exc, "message", None)
    response = getattr(exc, "response", None)
    body = getattr(exc, "body", None)

    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            body = error.get("message") or error.get("code")
        else:
            body = error
    elif body is None and response is not None:
        body = getattr(response, "text", None)

    if safe_message is not None:
        detail = " ".join(str(safe_message).split())
        if GEMINI_API_KEY:
            detail = detail.replace(GEMINI_API_KEY, "[REDACTED]")
        detail = detail[:240]
    elif body is not None:
        detail = " ".join(str(body).split())
        if GEMINI_API_KEY:
            detail = detail.replace(GEMINI_API_KEY, "[REDACTED]")
        detail = detail[:240]
    else:
        detail = ""

    if status_code in (401, 403) or str(status).upper() in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return "Gemini authentication failed. Verify GEMINI_API_KEY is valid and authorized."
    if status_code == 429:
        return "Gemini quota or rate limit reached. Check API quota and billing."
    if status_code is not None and 500 <= status_code < 600:
        return "Gemini is temporarily unavailable. Please try again later."
    if status_code == 404:
        return f"Gemini model '{GEMINI_MODEL}' was not found or is unavailable."
    if status_code == 400:
        return "Gemini rejected the request (HTTP 400). Verify the key and model configuration."
    if status_code is not None:
        suffix = f": {detail}" if detail else ""
        return f"Gemini API request failed (HTTP {status_code}; {error_name}){suffix}"

    lowered = error_name.lower()
    if "timeout" in lowered:
        return "Gemini request timed out. Please try again."
    if "connection" in lowered or "network" in lowered:
        return "Could not connect to Gemini. Check your network connection."
    if "unauth" in lowered or "permission" in lowered:
        return "Gemini authentication or permission failed."
    return (
        f"Gemini API request failed ({error_name}). "
        "No credential details were logged."
    )


def _is_retryable_error(exc: Exception) -> bool:
    status_code = getattr(exc, "code", None)
    if status_code is None:
        status_code = getattr(exc, "status_code", None)
    if status_code in (500, 502, 503, 504):
        return True

    error_name = type(exc).__name__.lower()
    return any(token in error_name for token in ("timeout", "connection", "network"))


def ask_review_question_with_status(
    question: str,
    knowledge_summary: Dict[str, Any] | None = None,
) -> Tuple[str, str]:
    if not isinstance(question, str) or not question.strip():
        return "Please enter a question.", "failed"

    if genai is None:
        return (
            "The google-genai SDK is not installed. "
            "Run: .venv\\Scripts\\python.exe -m pip install google-genai",
            "failed",
        )

    api_key = _get_gemini_api_key()
    if not api_key:
        return _missing_key_message(), "missing_key"

    try:
        summary = (
            knowledge_summary
            if knowledge_summary is not None
            else load_knowledge_summary()
        )
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            "Use only the following structured project results. "
            "Do not use outside information or infer missing numbers.\n\n"
            f"{json.dumps(summary, ensure_ascii=False, indent=2)}\n\n"
            f"Question: {question.strip()}"
        )
        client = genai.Client(api_key=api_key)
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        max_output_tokens=700,
                    ),
                )
                break
            except Exception as exc:
                if attempt == 0 and _is_retryable_error(exc):
                    time.sleep(1)
                    continue
                return _api_error_message(exc), "failed"
        answer = (response.text or "").strip()
        if not answer:
            return "Gemini returned no answer.", "failed"
        return answer, "success"
    except Exception as exc:
        return _api_error_message(exc), "failed"


def ask_review_question(
    question: str,
    knowledge_summary: Dict[str, Any] | None = None,
) -> str:
    answer, _ = ask_review_question_with_status(question, knowledge_summary)
    return answer
