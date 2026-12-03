# Run Amazon Review Intelligence

## Next.js + FastAPI

Install dependencies from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the backend in the first terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

In a second terminal, install frontend packages and start Next.js:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open `http://localhost:3000`. FastAPI's interactive endpoint docs are at
`http://localhost:8000/docs`.

Set the optional Gemini API key before starting the backend:

```powershell
$env:GEMINI_API_KEY="your_api_key"
```

The API reads the key from the existing root `.env` as well.

## Existing Streamlit app

From the project directory:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local Streamlit URL shown in the terminal.
