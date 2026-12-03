# Amazon Review Intelligence

Amazon Review Intelligence provides a Next.js dashboard and a FastAPI service
for analyzing customer reviews with the project's saved TF-IDF and Logistic
Regression artifacts. The API also returns confidence, token-level
explanations, and rule-assisted aspect sentiment. Gemini can answer questions
about the saved evaluation summary or an uploaded batch when `GEMINI_API_KEY`
is configured.

## Run locally

Install the Python dependencies from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the API in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Install and start the frontend in another terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The API documentation is
available at [http://localhost:8000/docs](http://localhost:8000/docs).

The frontend defaults to `http://localhost:8000`. To use another API address,
set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` before starting Next.js.
Set `FRONTEND_ORIGIN` on the API if the browser frontend uses a different
origin. Gemini is optional; configure `GEMINI_API_KEY` in the backend
environment (or the existing root `.env`) to enable AI Insights.

The dashboard labels its metrics by source: model metrics use the held-out
test set, while aspect aggregates use the saved 50,000-review training
demonstration sample. Aspect extraction is limited to the project's controlled
vocabulary and is not a separately validated aspect classifier. Batch uploads
are limited to 5,000 reviews per request.

## Existing Streamlit app

The original Streamlit interface remains available:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```