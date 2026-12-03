# Amazon Review Sentiment Analysis
## Complete Project Structure and Technical Documentation

## Documentation Purpose

This document describes the actual files, folders, pipeline, artifacts, APIs, frontends, and configurations present in the project. It distinguishes active application components from historical experiments and generated outputs. Where a value could not be established from project files, it is identified as not explicitly documented or not verified.

# 1. Project Overview

Amazon Review Sentiment Analysis is a machine-learning and data-intelligence project for processing Amazon customer-review text.

- **Project objective:** Predict whether a customer review is positive or negative, expose confidence and text-level explanatory signals, identify controlled product aspects, and provide natural-language interpretation of saved results.
- **Primary input:** Customer-review text in `review_body`.
- **Primary output:** `Positive`, `Negative`, or `Uncertain`; confidence and positive/negative probabilities; influential TF-IDF features; recognized aspects and aspect sentiment.
- **ML approach:** Word and word-bigram TF-IDF features with Logistic Regression.
- **Final model:** An unweighted Logistic Regression model with `C=1.0`, trained on a deterministic 1,000,000-review subset.
- **Explainability:** Local coefficient contributions from TF-IDF features and Platt-sigmoid-calibrated probabilities.
- **Aspect sentiment:** Rule-assisted controlled-vocabulary extraction; it is not a separately trained aspect classifier.
- **LLM/AI layer:** Gemini is the active Next.js/API query integration. Groq is also supported by standalone/experimental integration code.
- **Current UI:** Next.js 15 dashboard plus a FastAPI backend.
- **Legacy UI:** Streamlit.
- **Deployment evidence:** Local development commands and Next.js/FastAPI configuration are present. No complete production deployment configuration or hosted-service deployment evidence is documented.

# 2. Technology Stack

### Machine Learning
- Python
- scikit-learn
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- TF-IDF
- joblib

### Data Processing
- pandas
- NumPy
- PyArrow
- SQLite, used temporarily during data preparation

### Backend
- FastAPI
- Uvicorn
- Pydantic

### Frontends
- Next.js 15
- React 19
- TypeScript
- Streamlit

### Visualization
- Matplotlib
- Plotly
- Frontend CSS-based charts

### AI/LLM
- Google `google-genai` SDK
- Gemini
- Groq SDK, in supporting code

### Frontend Build and Tooling
- npm
- TypeScript compiler
- Next.js build/start scripts

# 3. Complete Project Folder Structure

The following tree covers project source, data stages, frontend/backend, and generated project artifacts. Local environments and dependency/build caches are omitted.

```text
project-root/
├── archive/
│   └── Massive Amazon Reviews Collection (14M Lines) for NLP Projects.csv
├── backend/
│   ├── __init__.py
│   └── main.py
├── EDA_Results/
│   ├── logs/
│   ├── plots/
│   ├── reports/
│   ├── samples/
│   └── statistics/
├── frontend/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── next-env.d.ts
│   ├── next.config.ts
│   ├── package.json
│   └── tsconfig.json
├── ML_Preparation/
│   ├── train.parquet
│   ├── validation.parquet
│   ├── test.parquet
│   ├── logs/
│   ├── reports/
│   └── statistics/
├── ML_Feature_Engineering/
│   ├── models/
│   ├── logs/
│   ├── samples/
│   └── statistics/
├── ML_Models/
│   ├── evaluation/
│   ├── reports/
│   └── saved_models/
├── .env.example
├── .gitignore
├── app.py
├── amazon_eda.py
├── aspect_sentiment.py
├── evaluate_final_test.py
├── explain_sentiment.py
├── gemini_llm.py
├── groq_llm.py
├── prepare_amazon_data.py
├── requirements.txt
├── review_analyzer.py
├── RUN_APP.md
├── stage8_confidence_explainability.py
├── stage9_aspect_sentiment.py
├── stage10_gemini_query.py
├── stage10_groq_query.py
├── train_amazon_baselines.py
├── tune_logistic_regression.py
├── README.md
└── Amazon_Reviews_EDA.ipynb
```

# 4. Folder-by-Folder Explanation

## `archive/`
**Purpose:** Stores the original source CSV.  
**Classification:** Supporting/source data.  
**Contents:** A 14.2-million-row Amazon review collection CSV.  
**Role:** Input for EDA and data preparation. The directory is ignored by Git, and the original CSV is verified not to be modified by the preparation scripts.

## `EDA_Results/`
**Purpose:** Contains exploratory data analysis outputs.  
**Classification:** Generated artifacts/historical supporting stage.  
**Contents:** Logs, plots, report, sample CSVs, and descriptive statistics.

## `ML_Preparation/`
**Purpose:** Holds leakage-safe train, validation, and test partitions.  
**Classification:** Data artifacts and supporting stage.

## `ML_Feature_Engineering/`
**Purpose:** Holds TF-IDF preprocessing and its example artifacts.  
**Classification:** Active feature artifact plus generated outputs.

## `ML_Models/`
**Purpose:** Holds model artifacts, evaluation evidence, and stage reports.  
**Classification:** Mix of active runtime artifacts and historical/generated evaluation files.

## `backend/`
**Purpose:** FastAPI service for health checks, the dashboard, single and batch prediction, and Gemini insights.  
**Classification:** Active production application backend.

## `frontend/`
**Purpose:** Next.js user interface.  
**Classification:** Active production application frontend.

## Root-level Python files
**Purpose:** Stage scripts and runtime modules for preparation, training, evaluation, explainability, aspect analysis, LLM integration, and the legacy Streamlit UI.  
**Classification:** Mixed active runtime, supporting stage, experimental, and legacy modules.

# 5. File-by-File Documentation

## `backend/main.py`
**Location:** `backend/main.py`  
**Purpose:** FastAPI entry point and HTTP API implementation.  
**Responsibilities:** Loads the review analyzer; serves health and dashboard data; performs single/batch analysis; aggregates batch summaries; sends structured evidence to Gemini.  
**Inputs:** HTTP JSON request bodies and the saved evaluation JSON/model artifacts.  
**Outputs:** JSON health, dashboard, prediction, batch, and insight responses.  
**Dependencies:** FastAPI, Pydantic, `review_analyzer.py`, `gemini_llm.py`, `llm_knowledge_summary.json`.  
**Used By:** Next.js and API clients.  
**Pipeline Stage:** Application serving and LLM orchestration.  
**Classification:** Active.

## `backend/__init__.py`
**Location:** `backend/__init__.py`  
**Purpose:** Marks `backend` as an importable Python package.  
**Classification:** Supporting.

## `frontend/app/page.tsx`
**Location:** `frontend/app/page.tsx`  
**Purpose:** Implements the complete dashboard UI and API integration.  
**Responsibilities:** Navigation, dashboard loading, single review analysis, CSV upload/parsing, batch analysis, CSV export, and Gemini questions.  
**Inputs:** API responses and user-entered text/CSV.  
**Outputs:** Dashboard visualizations and analysis tables/cards.  
**Dependencies:** React, Next.js, FastAPI endpoints, `globals.css`.  
**Used By:** Browser users.  
**Pipeline Stage:** User interface.  
**Classification:** Active.

## `frontend/app/layout.tsx`
**Location:** `frontend/app/layout.tsx`  
**Purpose:** Defines the Next.js root layout and page metadata.  
**Classification:** Active.

## `frontend/app/globals.css`
**Location:** `frontend/app/globals.css`  
**Purpose:** Contains all application styling and responsive rules.  
**Classification:** Active.

## `frontend/package.json`
**Location:** `frontend/package.json`  
**Purpose:** Defines Next.js frontend dependencies and scripts.  
**Scripts:** `dev`, `build`, `start`, and `lint` (`tsc --noEmit`).  
**Classification:** Active configuration.

## `frontend/next.config.ts`
**Location:** `frontend/next.config.ts`  
**Purpose:** Sets Next.js tracing root to the frontend process working directory.  
**Classification:** Active configuration.

## `review_analyzer.py`
**Location:** `review_analyzer.py`  
**Purpose:** Main runtime orchestration for one review or a list of reviews.  
**Responsibilities:** Loads the model/vectorizer/calibrator; cleans text; rejects blank/very-short input; invokes overall and aspect sentiment; generates coefficient explanations.  
**Used By:** FastAPI and Streamlit.  
**Pipeline Stage:** Application inference.  
**Classification:** Active runtime.

## `aspect_sentiment.py`
**Location:** `aspect_sentiment.py`  
**Purpose:** Controls rule-assisted aspect extraction and aspect sentiment.  
**Responsibilities:** Cleans text; loads artifacts; defines 16 canonical aspects and 101 alias mappings; extracts aspect mentions; creates local contexts; scores context with Logistic Regression; applies calibrated probabilities and uncertainty thresholds.  
**Used By:** `review_analyzer.py`, Stage 9, and optional LLM scripts.  
**Pipeline Stage:** Aspect analysis.  
**Classification:** Active runtime plus supporting stage implementation.

## `explain_sentiment.py`
**Location:** `explain_sentiment.py`  
**Purpose:** Standalone demonstration of coefficient-level sentiment explainability.  
**Outputs:** Demo prediction and top positive/negative feature names.  
**Classification:** Supporting/legacy demonstration; the runtime does not depend on this file directly.

## `stage8_confidence_explainability.py`
**Location:** `stage8_confidence_explainability.py`  
**Purpose:** Implements Stage 8 probability calibration and explainability.  
**Responsibilities:** Uses validation data; fits a Platt sigmoid calibrator; produces calibration comparisons/plots; extracts positive/negative coefficients; saves the calibrated artifact and report.  
**Classification:** Supporting stage script/historical implementation.

## `stage9_aspect_sentiment.py`
**Location:** `stage9_aspect_sentiment.py`  
**Purpose:** Runs the Stage 9 aspect-analysis demonstration and preserves critical artifact hashes.  
**Outputs:** Aspect mappings, counts, summaries, validation/demo CSVs, plots, and report.  
**Classification:** Supporting stage script.

## `gemini_llm.py`
**Location:** `gemini_llm.py`  
**Purpose:** Gemini natural-language query integration.  
**Responsibilities:** Reads `GEMINI_API_KEY` or root `.env`; loads the LLM knowledge summary; sends a constrained structured prompt; retries retryable failures; redacts key material from errors.  
**Used By:** FastAPI and Streamlit.  
**Classification:** Active LLM integration.

## `groq_llm.py`
**Location:** `groq_llm.py`  
**Purpose:** Groq query and review-explanation integration.  
**Classification:** Supporting/alternate LLM implementation; not called by the Next.js API.

## `stage10_gemini_query.py`
**Location:** `stage10_gemini_query.py`  
**Purpose:** Interactive Gemini query layer and Stage 10 demo report.  
**Classification:** Supporting/demo/experimental.

## `stage10_groq_query.py`
**Location:** `stage10_groq_query.py`  
**Purpose:** Builds the LLM knowledge summary and provides a Groq query demonstration.  
**Classification:** Supporting/alternate LLM experiment.

## `prepare_amazon_data.py`
**Location:** `prepare_amazon_data.py`  
**Purpose:** Prepares leakage-safe train/validation/test Parquet files.  
**Responsibilities:** Validates schema, hashes exact review text, assigns SHA-256 text groups deterministically, preserves conflicting labels, writes splits, and verifies no cross-split text overlap.  
**Classification:** Supporting pipeline stage.

## `train_amazon_baselines.py`
**Location:** `train_amazon_baselines.py`  
**Purpose:** Fits baseline TF-IDF and three classical baseline models.  
**Classification:** Historical training stage.

## `tune_logistic_regression.py`
**Location:** `tune_logistic_regression.py`  
**Purpose:** Performs controlled Logistic Regression tuning on the 1M-review subset.  
**Classification:** Supporting/historical training stage.

## `evaluate_final_test.py`
**Location:** `evaluate_final_test.py`  
**Purpose:** Performs the one-time final test evaluation and error/confidence analysis.  
**Classification:** Historical evaluation stage.

## `app.py`
**Location:** `app.py`  
**Purpose:** Original Streamlit application.  
**Responsibilities:** Single/batch analysis, dashboard-style sections, charts, Gemini insights, CSV upload, and CSV download.  
**Used By:** Streamlit users.  
**Classification:** Legacy/currently available alternate frontend.

## `amazon_eda.py`
**Location:** `amazon_eda.py`  
**Purpose:** Runs EDA over the original CSV and writes reports/plots/statistics.  
**Classification:** Supporting/generated EDA stage.

## `Amazon_Reviews_EDA.ipynb`
**Location:** `Amazon_Reviews_EDA.ipynb`  
**Purpose:** Notebook-based EDA work.  
**Classification:** Supporting/possibly experimental.

## `README.md`
**Location:** `README.md`  
**Purpose:** Main local run instructions and architecture summary.  
**Classification:** Documentation.

## `RUN_APP.md`
**Location:** `RUN_APP.md`  
**Purpose:** Concise Next.js, FastAPI, and Streamlit run instructions.  
**Classification:** Documentation.

## `requirements.txt`
**Location:** `requirements.txt`  
**Purpose:** Backend and data-science Python dependencies.  
**Classification:** Active configuration.

## `.env.example`
**Location:** `.env.example`  
**Purpose:** Documents optional Gemini and Groq environment variables without real secrets.  
**Classification:** Active configuration template.

# 6. Machine Learning Pipeline

```mermaid
flowchart TD
    A[Original Amazon Review CSV] --> B[EDA]
    A --> C[Data Preparation]
    C --> D[Train Parquet]
    C --> E[Validation Parquet]
    C --> F[Test Parquet]
    D --> G[1M-row Stratified Training Subset]
    G --> H[TF-IDF Vectorizer]
    H --> I[Baseline Models]
    I --> J[Logistic Regression Tuning]
    J --> K[Best Logistic Regression]
    E --> L[Calibration and Heldout Validation]
    L --> M[Platt Sigmoid Calibrator]
    K --> N[Saved Application Model]
    H --> N
    M --> N
    F --> O[Final Test Evaluation]
    N --> P[ReviewAnalyzer]
    P --> Q[Overall Sentiment]
    P --> R[Confidence]
    P --> S[Coefficient Explanation]
    P --> T[Rule-Based Aspects]
    T --> U[Structured Results]
    U --> V[Next.js/FastAPI UI]
    U --> W[Gemini Insights]
```

# 7. Dataset

### Source
- **Name:** Massive Amazon Reviews Collection (14M Lines) for NLP Projects
- **Location:** `archive/Massive Amazon Reviews Collection (14M Lines) for NLP Projects.csv`
- **Original size:** 14,248,118 rows
- **Rows retained after removing missing review text:** 14,247,782
- **Rows removed:** 336
- **Format:** CSV, then Parquet train/validation/test partitions

### Schema
- `review_body`: text feature
- `label`: binary target, `0 = Negative`, `1 = Positive`
- `Unnamed: 0`: provenance column excluded from modeling

### Label distribution in original EDA
- Negative: 4,368,917, 30.6631%
- Positive: 9,879,201, 69.3369%

### Missing and duplicate data
- Missing review text: 336 rows, 0.0024%
- Missing labels: none
- Unique review texts: 12,772,775
- Repeated review texts: 446,507
- Duplicate rows beyond first: 1,475,007
- Consistently labeled duplicate groups: 441,827
- Conflicting-label duplicate groups: 4,680
- Rows in conflicting duplicate groups: 335,862

### Split
| Split | Rows | Negative | Positive | Unique Groups |
|---|---:|---:|---:|---:|
| Train | 11,387,935 | 3,492,168 | 7,895,767 | 10,214,840 |
| Validation | 1,432,559 | 438,237 | 994,322 | 1,278,760 |
| Test | 1,427,288 | 438,451 | 988,837 | 1,279,175 |

### Leakage prevention
- Exact UTF-8 `review_body` values were SHA-256 hashed.
- All occurrences of a text group were assigned to the same split.
- Conflicting duplicate labels were preserved and assigned wholly to one deterministic split.
- Train/validation overlap: 0
- Train/test overlap: 0
- Validation/test overlap: 0
- The original CSV was not modified.

# 8. Feature Engineering

The saved vectorizer is `ML_Feature_Engineering/models/tfidf_vectorizer.pkl`.

| Setting | Actual Value |
|---|---|
| Analyzer | word |
| N-gram range | 1 to 2 words |
| Minimum document frequency | 5 |
| Maximum document frequency | 0.95 |
| Maximum features | 100,000 |
| Sublinear TF | True |
| Sparse dtype | float32 |
| Learned vocabulary/features | 100,000 |
| Vectorizer fit sample | 1,000,000 reviews |
| Full training rows | 11,387,935 |

The EDA/baseline script fit TF-IDF only on a deterministic 1M-row stratified reservoir subset because of memory constraints. It did not fit the vectorizer on validation or test data. Validation and test text are transformed only with `transform()`.

TF-IDF converts a review to a sparse numeric vector. Each feature represents a word or word pair, weighted by term frequency and inverse document frequency.

# 9. Machine Learning Models

## Baseline Logistic Regression
- **Purpose:** Initial validation baseline.
- **Training:** 1M stratified training subset with balanced class weights.
- **Saved artifact:** `ML_Models/saved_models/logistic_regression.pkl`
- **Validation accuracy:** 0.907187
- **Validation macro F1:** 0.893689
- **Status:** Experimental/baseline; superseded for production runtime by the tuned model.

## Linear SVM
- **Purpose:** Baseline comparison.
- **Saved artifact:** `ML_Models/saved_models/linear_svm.pkl`
- **Validation accuracy:** 0.903958
- **Validation macro F1:** 0.889624
- **Status:** Experimental/not used by the application.

## Naive Bayes
- **Purpose:** Baseline comparison.
- **Saved artifact:** `ML_Models/saved_models/naive_bayes.pkl`
- **Validation accuracy:** 0.887915
- **Validation macro F1:** 0.862410
- **Status:** Experimental/not used by the application.

## Tuned Logistic Regression
- **Purpose:** Selected model.
- **Training:** 1M stratified subset, `C=1.0`, `class_weight=None`, `solver=lbfgs`, `max_iter=300`, random seed 42.
- **Validation accuracy:** 0.916266
- **Validation macro F1:** 0.899423
- **Saved artifact:** `ML_Models/saved_models/best_logistic_regression.pkl`
- **Status:** Active production classifier.

## Calibrated Logistic Regression
- **Purpose:** Improve positive-class probability reliability.
- **Method:** Platt sigmoid using the logit of the raw positive probability.
- **Calibration data:** 100,000 validation rows.
- **Disjoint heldout data:** 300,000 validation rows.
- **Saved artifact:** `ML_Models/saved_models/calibrated_logistic_regression.pkl`
- **Status:** Active probability calibration artifact when present.

# 10. Model Evaluation

## Baseline validation comparison
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.907187 | 0.893689 |
| Linear SVM | 0.903958 | 0.889624 |
| Naive Bayes | 0.887915 | 0.862410 |

## Logistic Regression tuning validation
| C | Class Weight | Accuracy | Macro F1 |
|---:|---|---:|---:|
| 1.0 | None | 0.916266 | 0.899423 |
| 2.0 | balanced | 0.907528 | 0.894041 |
| 1.0 | balanced | 0.905394 | 0.891749 |
| 0.5 | balanced | 0.904024 | 0.890322 |

## Final test results
| Model | Test Rows | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1,427,288 | 0.916451 | 0.908643 | 0.892464 | 0.899926 | 0.915607 |

### Test class metrics
- Negative: precision 0.8904, recall 0.8303, F1 0.8593
- Positive: precision 0.9269, recall 0.9547, F1 0.9406
- Confusion matrix: actual Negative/Positive predicted Negative/Positive = `[[364028, 74423], [44826, 944011]]`
- Total errors: 119,249

### Calibration metrics
| Model | Brier Score | Log Loss |
|---|---:|---:|
| Raw Logistic Regression | 0.06353789 | 0.21845844 |
| Calibrated Logistic Regression | 0.06291700 | 0.21621765 |

# 11. Saved Model Artifacts

| Artifact | Purpose | Used By |
|---|---|---|
| `tfidf_vectorizer.pkl` | Fitted 100K-feature TF-IDF vectorizer | Runtime analyzer, explanation/aspect code, Stage scripts |
| `best_logistic_regression.pkl` | Selected tuned Logistic Regression model | Runtime analyzer |
| `calibrated_logistic_regression.pkl` | Base model, vectorizer, and Platt calibrator bundle | Runtime analyzer/aspect/explanation modules |
| `logistic_regression.pkl` | Baseline Logistic Regression | Historical baseline only |
| `linear_svm.pkl` | Baseline Linear SVM | Historical baseline only |
| `naive_bayes.pkl` | Baseline Naive Bayes | Historical baseline only |
| `best_model_metadata.csv` | Selected model and tuning metadata | Final test verification |
| `model_metadata.csv` | Baseline model metadata | Historical comparison |
| `calibration_metadata.csv` | Calibration method and subset details | Documentation/evaluation |

Runtime modules use `calibrated_logistic_regression.pkl` when it exists. That artifact stores the base model, vectorizer, and calibrator. Otherwise they load `best_logistic_regression.pkl` and the saved TF-IDF vectorizer without calibrated probabilities.

# 12. Prediction Workflow

1. A user submits text through Next.js or Streamlit.
2. FastAPI validates review length and non-empty text.
3. `ReviewAnalyzer` cleans HTML entities, control characters, whitespace, and lowercase text.
4. Reviews with fewer than two words are returned as `Uncertain` with zero confidence.
5. Overall sentiment is computed from the TF-IDF vector and calibrated/raw model probability.
6. Confidence is the maximum of the positive and negative class probabilities.
7. The overall result is uncertain if confidence is below 0.55.
8. Aspect aliases are searched in the cleaned review text.
9. A local context is extracted around each canonical aspect.
10. TF-IDF/Logistic Regression scores each aspect context.
11. Aspect confidence below 0.60 is uncertain; cue-word/context rules may also make it uncertain.
12. Logistic Regression coefficients multiplied by local TF-IDF values identify top positive and negative feature contributions.
13. The API returns structured JSON to the frontend.

# 13. Confidence and Explainability

### Confidence
- Raw positive probability comes from `model.predict_proba()`.
- Negative probability is `1 - positive`.
- Confidence is `max(positive, negative)`.
- If raw calibrated confidence is below 0.55, overall sentiment is `Uncertain`.
- Confidence is not a calibrated probability of correctness unless the Stage 8 calibrator is active.

### Calibration
- Stage 8 used 100,000 validation rows to fit a Platt sigmoid.
- It evaluated the calibrator on a disjoint 300,000-row validation heldout set.
- Calibration improved Brier score and log loss and the code considers a meaningful improvement present.
- The runtime prefers calibrated probabilities.

### Explainability
- For each TF-IDF feature found in the review, contribution = TF-IDF value × Logistic Regression coefficient.
- Positive-coefficient features are sorted by contribution.
- Negative-coefficient features are sorted by absolute contribution.
- The application reports up to 10 positive and 10 negative features, while the UI displays up to eight explanation rows.

# 14. Aspect-Level Sentiment

The project defines 16 canonical aspects:

Battery, Screen/Display, Camera, Audio/Sound, Performance, Quality, Price/Value, Durability, Design, Size/Weight, Delivery/Shipping, Packaging, Ease of Use, Customer Service, Storage/Memory, and Connectivity.

The mapping contains 101 alias entries. Examples include `battery life`, `charger`, `screen`, `camera`, `price`, `delivery`, `easy to use`, and `wifi`.

Each canonical aspect is reported at most once per review. The process is:

1. Lowercase and normalize the review.
2. Find alias matches using word-boundary regexes.
3. Overlap-match aliases and keep the canonical aspect.
4. Extract a local context around the mention.
5. Score the context with the fitted model/calibrator.
6. Apply positive/negative cue words and the 0.60 confidence threshold.

Aspect aggregate evidence comes from a reproducible stratified 50,000-review training sample. No aspect-level ground truth or aspect-level accuracy is available. The 50,000-row sample is a demonstration scope, not a full-dataset result.

# 15. Gemini / LLM Integration

The LLM is not the sentiment classifier or aspect classifier.

Architecture:

```text
ML prediction + aspect evidence
        ↓
Structured JSON/evaluation summary
        ↓
Gemini
        ↓
Natural-language answer
```

Gemini receives a compact `llm_knowledge_summary.json` by default or a current batch summary supplied by the frontend/API. Its system prompt states that the ML pipeline is the source of truth and forbids inventing counts or inferring missing data.

Configuration:
- Environment variable: `GEMINI_API_KEY`
- Optional model variable: `GEMINI_MODEL`
- Default model in `gemini_llm.py`: `gemini-3.5-flash-lite`
- The module can read the API key from a root `.env`.
- The key must never be placed in frontend code or committed.

Groq support exists in `groq_llm.py` and Stage 10 scripts. The Groq model name is `openai/gpt-oss-20b`, but Groq is not used by the active FastAPI endpoint.

# 16. Frontend

## Active: Next.js

### Pages and views
The Next.js application is a single page with four client-side views:

- Dashboard
- Review Analyzer
- Batch Analysis
- AI Insights

### Dashboard
Loads `/api/dashboard` and `/api/health`. It displays held-out test metrics, aspect counts, the aspect breakdown table, and limitations.

### Review Analyzer
Submits text to `/api/analyze`, then displays sentiment, confidence, probabilities, explanation signals, and aspect cards.

### Batch Analysis
- Accepts CSV files.
- Requires a header row and at least one data row.
- Detects a review/text/body-like header when available.
- Lets the user select the text column.
- Sends up to 5,000 reviews.
- Displays sentiment counts, result table, and downloads `review-analysis.csv`.

### AI Insights
Sends a question and optional latest batch summary to `/api/insights`.

## Legacy: Streamlit

`app.py` provides a Streamlit sidebar, single-review analysis, batch analysis, Gemini questions, Matplotlib charts, and CSV download. It uses `ReviewAnalyzer` directly and is not the Next.js dashboard backend.

# 17. Backend and API

Framework: FastAPI 1.0.0 API title, version `1.0.0`.

| Method | Endpoint | Purpose | Request | Response |
|---|---|---|---|---|
| GET | `/api/health` | Loads/health-checks saved artifacts | None | `{status: "ok"|"unavailable"}` |
| GET | `/api/dashboard` | Loads saved dashboard summary | None | Model, scope, aspects, limitations |
| POST | `/api/analyze` | Analyzes one review | `{review}` | Sentiment, confidence, probabilities, explanation, aspects |
| POST | `/api/analyze/batch` | Analyzes up to 5,000 reviews | `{reviews: [...]}` | Results plus aggregate summary |
| POST | `/api/insights` | Queries Gemini | `{question, batch_summary?}` | `{answer}` |

### Validation
- Single review: 1–20,000 characters.
- Batch: 1–5,000 strings.
- Each batch item must be text.
- Empty batch items become uncertain blank-review results.
- Insight question: 1–4,000 characters.

### CORS
CORS allows methods `GET` and `POST`; allowed origins default to `http://localhost:3000` and `http://127.0.0.1:3000` or `FRONTEND_ORIGIN`.

# 18. Frontend-to-Backend Communication

```mermaid
flowchart LR
    User --> NextJS[Next.js UI]
    NextJS -->|HTTP JSON| FastAPI
    FastAPI --> ReviewAnalyzer
    ReviewAnalyzer --> TFIDF[TF-IDF]
    TFIDF --> Model[Logistic Regression]
    ReviewAnalyzer --> Aspects[Rule-Based Aspects]
    Model --> Prediction
    Model --> Confidence
    ReviewAnalyzer --> Explanation
    Prediction --> FastAPI
    Confidence --> FastAPI
    Explanation --> FastAPI
    Aspects --> FastAPI
    FastAPI -->|JSON| NextJS
    FastAPI --> Gemini
    Gemini -->|Natural-language insight| FastAPI
```

# 19. Batch Analysis

- **Accepted format:** CSV with a header row.
- **Maximum request:** 5,000 reviews.
- **Maximum review length:** 20,000 characters.
- **Review-column selection:** User chooses one parsed CSV column.
- **Processing:** Each row is passed through the same `ReviewAnalyzer`; blank rows receive a deterministic uncertain blank result.
- **Summary:** Review count, sentiment counts, mean confidence, and per-aspect positive/negative/uncertain counts.
- **Export:** Browser creates a CSV named `review-analysis.csv`.

# 20. Visualization and Dashboard

## EDA visualizations
- Missing values
- Sentiment distribution
- Review-length distribution
- Class imbalance
- Sentiment vs review length
- Top words
- Top bigrams

## Model visualizations
- Baseline confusion matrices
- Final test confusion matrix
- Confidence distribution
- Calibration reliability curve
- Top sentiment-feature plot

## Aspect visualizations
- Top aspects
- Aspect sentiment distribution
- Most problematic aspects
- Most positively discussed aspects

## Next.js dashboard visualizations
- Top aspect bars
- Held-out model metrics
- Aspect sentiment table
- Sentiment confidence bars
- Batch sentiment cards

# 21. Configuration and Environment Variables

| Variable | Purpose | Default/Behavior |
|---|---|---|
| `GEMINI_API_KEY` | Enables Gemini insights | Missing when absent |
| `GEMINI_MODEL` | Overrides Gemini model | `gemini-3.5-flash-lite` |
| `GROQ_API_KEY` | Enables optional Groq scripts | Placeholder if absent |
| `NEXT_PUBLIC_API_URL` | Frontend FastAPI URL | `http://localhost:8000` |
| `FRONTEND_ORIGIN` | Allowed browser origin(s), comma-separated | Localhost origins |
| `LOG_LEVEL` | Python logging level | `INFO` |

`NEXT_PUBLIC_*` variables are browser-visible. Secrets must not use this prefix.

# 22. Dependencies

## Python
| Package | Purpose |
|---|---|
| groq | Optional Groq integration |
| google-genai | Gemini integration |
| streamlit | Legacy frontend |
| fastapi | API backend |
| uvicorn | ASGI server |
| joblib | Model/vectorizer serialization |
| scikit-learn | ML models, TF-IDF, metrics |
| pandas | Data manipulation |
| NumPy | Numerical operations |
| matplotlib | Visualizations |
| pyarrow | Parquet I/O |

## Frontend
| Package | Purpose |
|---|---|
| next | Framework and server |
| react | UI components |
| react-dom | React rendering |
| typescript | Type checking/build tooling |

# 23. How to Run the Project

From the project root:

### Create/select the Python environment
The project includes a local `.venv`. The documentation commands below assume Windows PowerShell.

### Backend
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

FastAPI: `http://localhost:8000`

### Next.js frontend
```powershell
Set-Location frontend
npm install
npm run dev
```

Frontend: `http://localhost:3000`

### Streamlit
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Gemini
Set `GEMINI_API_KEY` in the environment or root `.env` before starting the backend. Do not use the placeholder value as a real key.

# 24. Deployment Architecture

The Next.js configuration and package scripts are compatible with standard Next.js hosting, but the project contains no deployment manifest or production domain configuration.

Verified components:
- Next.js frontend
- Separate FastAPI backend
- `NEXT_PUBLIC_API_URL` for API address configuration
- `FRONTEND_ORIGIN` for CORS configuration
- Gemini key read from backend environment or root `.env`

No production deployment platform, hosted API URL, Dockerfile, Vercel configuration, or CI/CD pipeline was verified.

# 25. Security Considerations

- Real API keys should remain in environment variables or the ignored `.env`.
- `.env`, `.env.local`, `.env.*.local`, virtual environments, and frontend build/dependency directories are ignored by Git.
- Gemini and Groq error handling redacts configured key values.
- The frontend receives no API key; it communicates through FastAPI.
- CORS is restricted to configured origins.
- Review text is limited to 20,000 characters.
- Batch requests are limited to 5,000 items.
- Empty/invalid text is rejected or represented safely.
- Original and split data files are treated as read-only by model stages.
- The Groq module contains no real secret in the source; it includes only a placeholder.

# 26. Most Important Files

| File | Why It Is Important |
|---|---|
| `backend/main.py` | Active API entry point |
| `frontend/app/page.tsx` | Active frontend |
| `review_analyzer.py` | Runtime orchestration for prediction |
| `aspect_sentiment.py` | Aspect extraction and scoring |
| `ML_Feature_Engineering/models/tfidf_vectorizer.pkl` | Fitted feature representation |
| `ML_Models/saved_models/best_logistic_regression.pkl` | Final Logistic Regression model |
| `ML_Models/saved_models/calibrated_logistic_regression.pkl` | Calibrated runtime probabilities |
| `gemini_llm.py` | Active LLM integration |
| `ML_Models/evaluation/llm_knowledge_summary.json` | Dashboard and Gemini evidence |
| `ML_Preparation/train.parquet` | Training split |
| `ML_Preparation/validation.parquet` | Tuning/calibration split |
| `ML_Preparation/test.parquet` | Final held-out split |
| `stage8_confidence_explainability.py` | Calibration/explanation implementation |
| `stage9_aspect_sentiment.py` | Aspect stage implementation |
| `app.py` | Available legacy Streamlit frontend |
| `RUN_APP.md` | Verified local run documentation |

# 27. Source Code vs Generated Artifacts

## Source code
- Python stage scripts
- FastAPI module
- Streamlit application
- Next.js/TypeScript source
- CSS
- Configuration and documentation

## Generated artifacts
- Parquet splits
- TF-IDF vectorizer
- Saved `.pkl` models
- CSV evaluation tables
- JSON knowledge summary
- PNG plots
- Text reports/logs
- Model metadata

Source code and documentation should normally be reviewed and version-controlled. Generated artifacts may be ignored or distributed when reproducible training and evaluation outputs are required. The project `.gitignore` ignores the original archive, Parquet splits, virtual environments, frontend build/dependency directories, and local environment files.

# 28. Development Stages

1. **EDA:** `amazon_eda.py` generated `EDA_Results/`.
2. **Data preparation:** `prepare_amazon_data.py` created leakage-safe Parquet splits.
3. **Feature engineering:** `train_amazon_baselines.py` created TF-IDF and baseline models.
4. **Baseline evaluation:** Logistic Regression, Linear SVM, and Naive Bayes were compared on validation data.
5. **Tuning:** `tune_logistic_regression.py` compared configurations and saved the tuned Logistic Regression.
6. **Final test:** `evaluate_final_test.py` evaluated the tuned model once on test data.
7. **Calibration and explainability:** `stage8_confidence_explainability.py` produced the calibrator and feature tables.
8. **Aspect sentiment:** `stage9_aspect_sentiment.py` created controlled aspect mappings and 50,000-review aggregate evidence.
9. **LLM query layer:** Gemini and Groq query scripts were added.
10. **Application frontend/backend:** Streamlit existed; a FastAPI/Next.js architecture was added as the current dashboard.

# 29. Complete System Architecture

```mermaid
flowchart LR
    Dataset[Amazon Review CSV] --> Preparation
    Preparation --> Train[Train Split]
    Preparation --> Validation[Validation Split]
    Preparation --> Test[Test Split]
    Train --> Vectorizer[TF-IDF 100K features]
    Vectorizer --> BestModel[Logistic Regression]
    Validation --> Calibrator[Platt Sigmoid]
    Calibrator --> RuntimeArtifacts
    BestModel --> RuntimeArtifacts
    Vectorizer --> RuntimeArtifacts
    RuntimeArtifacts --> FastAPI
    FastAPI --> NextJS
    NextJS --> User
    FastAPI --> Prediction
    FastAPI --> Confidence
    FastAPI --> Explanation
    FastAPI --> AspectSentiment
    Prediction --> Evidence
    Confidence --> Evidence
    Explanation --> Evidence
    AspectSentiment --> Evidence
    Evidence --> Gemini
    Gemini --> AIInsights
    AIInsights --> NextJS
```

# 30. End-to-End Example

For the review: `"The battery lasts all day but the screen is terrible."`

1. Next.js submits the text to `/api/analyze`.
2. FastAPI validates it and invokes `ReviewAnalyzer`.
3. The text is HTML-decoded, lowercased, control characters removed, and whitespace normalized.
4. TF-IDF transforms the review using the 100K-feature vectorizer.
5. The Logistic Regression/calibrator predicts positive and negative probabilities.
6. Confidence is the larger class probability.
7. The overall sentiment is selected unless confidence is below 0.55.
8. Alias matching detects Battery and Screen/Display.
9. The algorithm extracts contexts and separately scores each aspect.
10. TF-IDF × coefficient values generate top positive and negative feature signals.
11. FastAPI returns the overall result, probabilities, explanation, and aspect array.
12. Next.js renders the model prediction, confidence bar, signals, and aspect cards.

This is an explanatory example. The exact probability and aspect values depend on the runtime model/calibrator and should be tested rather than assumed.

# 31. Troubleshooting

## `503 Review analysis is unavailable`
- Verify `best_logistic_regression.pkl`, `calibrated_logistic_regression.pkl` if intended, and `tfidf_vectorizer.pkl` exist.
- Run from the project root so relative paths resolve.

## Backend unavailable
- Start Uvicorn on port 8000.
- Verify the API URL in `NEXT_PUBLIC_API_URL`.

## CORS failure
- Set `FRONTEND_ORIGIN` to the exact frontend origin.

## Gemini missing key
- Set `GEMINI_API_KEY` or copy `.env.example` to `.env` and enter a key locally.

## Gemini SDK missing
- Install `google-genai` from `requirements.txt`.

## Gemini model or quota error
- Verify key authorization, model availability, quota, and network connectivity.

## Frontend build or lint issue
- Run `npm install` in `frontend/`.
- Run `npm run lint`.

## Port conflict
- Change or stop the process occupying port 3000 or 8000.

# 32. Maintenance and Future Development

## Frontend
Modify `frontend/app/page.tsx` for interactions and `frontend/app/globals.css` for styling. Update API types and request handling together.

## Backend
Modify `backend/main.py` for routes and validation. Preserve strict Pydantic limits and HTTP status semantics.

## ML models
Do not replace the saved model without matching the saved TF-IDF feature names and fitting class order `[0,1]`. Retrain and re-evaluate before updating final metrics.

## TF-IDF
Changing preprocessing or vectorizer configuration requires retraining dependent models and regenerating evaluation artifacts.

## Calibration
Changing calibration requires disjoint calibration and heldout data. The test set should remain untouched until final evaluation.

## Aspect logic
Update `ASPECT_MAPPING`, aliases, cue sets, context rules, and corresponding Stage 9 artifacts together.

## Gemini
Keep Gemini downstream of the ML/aspect pipeline. Preserve prompt restrictions and never send raw secrets or unsummarized credentials.

## Deployment
Configure frontend API URL and backend CORS explicitly. Do not expose backend secrets in Next.js browser variables.

# 33. Final Summary

The project contains a complete leakage-safe Amazon review ML pipeline with EDA, Parquet splits, TF-IDF, three baseline models, Logistic Regression tuning, final test evaluation, probability calibration, coefficient explainability, controlled aspect sentiment, Gemini/Groq query support, a FastAPI backend, and Next.js frontend.

The final production classifier is a tuned Logistic Regression model trained on a 1M-review stratified subset and evaluated on 1,427,288 test rows with 0.916451 accuracy and 0.899926 macro F1. The live runtime may apply a validation-fitted Platt-sigmoid calibrator.

Aspect analysis is rule-assisted and limited to 16 canonical aspects/101 aliases. Its aggregate evidence comes from a 50,000-review training demonstration sample. Gemini interprets structured ML and aspect evidence but does not classify sentiment itself. Streamlit remains a working legacy frontend, while Next.js/FastAPI is the current application architecture.
