"use client";

import { ChangeEvent, FormEvent, useEffect, useMemo, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const MAX_BATCH_ROWS = 5000;

type Sentiment = "Positive" | "Negative" | "Uncertain";
type Explanation = { feature: string; direction: string; contribution: number };
type Aspect = {
  aspect: string;
  sentiment: Sentiment;
  confidence: number;
  context: string;
};
type Analysis = {
  review: string;
  sentiment: Sentiment;
  confidence: number;
  positive_probability: number | null;
  negative_probability: number | null;
  explanation: Explanation[];
  aspects: Aspect[];
  warning?: string;
};
type BatchSummary = {
  scope: string;
  review_count: number;
  overall_sentiment: Record<string, number>;
  mean_overall_confidence: number | null;
  aspects: Record<
    string,
    { mentions: number; positive: number; negative: number; uncertain: number }
  >;
};
type Dashboard = {
  model: {
    model: string;
    test_rows: number;
    accuracy: number;
    macro_f1: number;
  };
  analysis_scope: {
    stage_9_training_reviews_processed: number;
    stage_9_sample_description: string;
  };
  aspects: Array<{
    aspect: string;
    mentions: number;
    positive: number;
    negative: number;
    uncertain: number;
    positive_percentage: number;
    negative_percentage: number;
  }>;
  limitations: string[];
};
type Page = "Dashboard" | "Review Analyzer" | "Batch Analysis" | "AI Insights";

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new Error("Cannot reach the API. Start the FastAPI server and try again.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "The request failed.";
    throw new Error(detail);
  }
  return body as T;
}

function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quoted) {
      if (char === '"' && text[index + 1] === '"') {
        cell += '"';
        index += 1;
      } else if (char === '"') {
        quoted = false;
      } else {
        cell += char;
      }
    } else if (char === '"' && cell.length === 0) {
      quoted = true;
    } else if (char === ",") {
      row.push(cell);
      cell = "";
    } else if (char === "\n") {
      row.push(cell.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += char;
    }
  }
  if (quoted) throw new Error("The CSV file contains an unterminated quoted field.");
  if (cell.length || row.length) {
    row.push(cell.replace(/\r$/, ""));
    rows.push(row);
  }
  return rows.filter((entry) => entry.some((value) => value.length > 0));
}

function SentimentTag({ value }: { value: string }) {
  return <span className={`tag ${value.toLowerCase()}`}>{value}</span>;
}

function Bar({ label, value, total, color }: { label: string; value: number; total: number; color: string }) {
  const percent = total ? (value / total) * 100 : 0;
  return (
    <div className="bar-row">
      <div className="bar-label"><span>{label}</span><strong>{value.toLocaleString()}</strong></div>
      <div className="bar-track"><div className="bar-fill" style={{ width: `${percent}%`, background: color }} /></div>
    </div>
  );
}

function AnalysisCard({ result }: { result: Analysis }) {
  return (
    <div className="analysis-grid fade-in">
      <section className="panel result-panel">
        <div className="panel-heading"><div><p className="eyebrow">MODEL PREDICTION</p><h2>Review verdict</h2></div><SentimentTag value={result.sentiment} /></div>
        <p className="review-quote">“{result.review}”</p>
        {result.warning && <p className="warning">{result.warning}</p>}
        <div className="confidence-title"><span>Confidence</span><strong>{(result.confidence * 100).toFixed(1)}%</strong></div>
        <div className="confidence-track"><div className="confidence-fill" style={{ width: `${result.confidence * 100}%` }} /></div>
        {result.positive_probability !== null && result.negative_probability !== null && (
          <div className="probabilities">
            <span>Positive {(result.positive_probability * 100).toFixed(1)}%</span>
            <span>Negative {(result.negative_probability * 100).toFixed(1)}%</span>
          </div>
        )}
      </section>
      <section className="panel">
        <div className="panel-heading"><div><p className="eyebrow">MODEL EXPLAINABILITY</p><h2>Top signals</h2></div></div>
        {result.explanation.length ? <div className="signal-list">
          {result.explanation.slice(0, 8).map((item, index) => (
            <div className="signal-row" key={`${item.feature}-${index}`}>
              <span>{item.feature}</span><SentimentTag value={item.direction} />
            </div>
          ))}
        </div> : <p className="muted">No influential terms were detected.</p>}
      </section>
      <section className="panel aspect-panel">
        <div className="panel-heading"><div><p className="eyebrow">ASPECT SENTIMENT</p><h2>What customers mention</h2></div></div>
        {result.aspects.length ? <div className="aspect-list">
          {result.aspects.map((item) => (
            <div className="aspect-item" key={item.aspect}>
              <div className="aspect-top"><strong>{item.aspect}</strong><SentimentTag value={item.sentiment} /></div>
              <p>{item.context}</p>
            </div>
          ))}
        </div> : <p className="muted">No recognized aspects were found in this review.</p>}
      </section>
    </div>
  );
}

export default function Home() {
  const [page, setPage] = useState<Page>("Dashboard");
  const [dashboard, setDashboard] = useState<Dashboard | null>(null);
  const [health, setHealth] = useState("Connecting");
  const [review, setReview] = useState("");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [batchRows, setBatchRows] = useState<string[][]>([]);
  const [batchHeaders, setBatchHeaders] = useState<string[]>([]);
  const [batchColumn, setBatchColumn] = useState(0);
  const [batchResults, setBatchResults] = useState<Analysis[]>([]);
  const [batchSummary, setBatchSummary] = useState<BatchSummary | null>(null);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [filename, setFilename] = useState("");

  useEffect(() => {
    api<Dashboard>("/api/dashboard")
      .then(setDashboard)
      .catch((reason: Error) => setError(reason.message));
    api<{ status: string }>("/api/health")
      .then((result) => setHealth(result.status === "ok" ? "API online" : "Artifacts unavailable"))
      .catch(() => setHealth("API offline"));
  }, []);

  const batchCounts = useMemo(() => batchResults.reduce<Record<string, number>>((acc, item) => {
    acc[item.sentiment] = (acc[item.sentiment] ?? 0) + 1;
    return acc;
  }, {}), [batchResults]);

  async function submitReview(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setAnalysis(null);
    try {
      const result = await api<Analysis>("/api/analyze", {
        method: "POST",
        body: JSON.stringify({ review }),
      });
      setAnalysis(result);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function loadCsv(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    try {
      const rows = parseCsv(await file.text());
      if (rows.length < 2) throw new Error("The CSV needs a header row and at least one review.");
      const headers = rows[0].map((header, index) => header.trim() || `Column ${index + 1}`);
      setBatchHeaders(headers);
      setBatchRows(rows.slice(1));
      setBatchColumn(Math.max(0, headers.findIndex((header) => /review|text|body/i.test(header))));
      setBatchResults([]);
      setBatchSummary(null);
      setFilename(file.name);
    } catch (reason) {
      setError((reason as Error).message);
      setBatchRows([]);
    }
  }

  async function runBatch() {
    setBusy(true);
    setError("");
    try {
      const reviews = batchRows.slice(0, MAX_BATCH_ROWS).map((row) => row[batchColumn] ?? "");
      const result = await api<{ results: Analysis[]; summary: BatchSummary }>("/api/analyze/batch", {
        method: "POST",
        body: JSON.stringify({ reviews }),
      });
      setBatchResults(result.results);
      setBatchSummary(result.summary);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function downloadBatch() {
    const csv = [
      ["review", "sentiment", "confidence", "aspects"].map(csvCell).join(","),
      ...batchResults.map((item) => [
        item.review,
        item.sentiment,
        item.confidence.toFixed(4),
        item.aspects.map((aspect) => `${aspect.aspect} (${aspect.sentiment})`).join("; "),
      ].map(csvCell).join(",")),
    ].join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "review-analysis.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  async function askInsights(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setAnswer("");
    try {
      const result = await api<{ answer: string }>("/api/insights", {
        method: "POST",
        body: JSON.stringify({ question, batch_summary: batchSummary }),
      });
      setAnswer(result.answer);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const nav: Page[] = ["Dashboard", "Review Analyzer", "Batch Analysis", "AI Insights"];

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={() => setPage("Dashboard")}><span className="brand-mark">R</span><span>Review<span className="brand-light">IQ</span></span></a>
        <div className="workspace-label">WORKSPACE</div>
        <nav>{nav.map((item, index) => (
          <button key={item} className={`nav-item ${page === item ? "active" : ""}`} onClick={() => { setPage(item); setError(""); }}>
            <span className="nav-icon">{["▦", "⌕", "▤", "✧"][index]}</span>{item}
          </button>
        ))}</nav>
        <div className="sidebar-bottom">
          <div className="model-status"><span className={`status-dot ${health === "API online" ? "online" : ""}`} /><span><strong>{health}</strong><small>TF-IDF · Logistic Regression</small></span></div>
          <p>Amazon Review Intelligence<br />Local ML workspace</p>
        </div>
      </aside>

      <section className="main-area">
        <header className="topbar"><div><span className="crumb">Workspace</span><span className="crumb-sep">/</span><strong>{page}</strong></div><span className="topbar-status"><i /> Model ready</span></header>
        <div className="content">
          {error && <div className="error-banner" role="alert"><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error">×</button></div>}

          {page === "Dashboard" && <div className="fade-in">
            <div className="page-intro"><div><p className="eyebrow">OVERVIEW</p><h1>Review intelligence</h1><p>Understand customer sentiment and product experience at a glance.</p></div><button className="primary-button" onClick={() => setPage("Review Analyzer")}>Analyze a review <span>→</span></button></div>
            {dashboard ? <>
              <div className="metric-grid">
                <Metric label="Test reviews evaluated" value={dashboard.model.test_rows.toLocaleString()} note="Held-out test set" icon="◉" />
                <Metric label="Model accuracy" value={`${(dashboard.model.accuracy * 100).toFixed(1)}%`} note={dashboard.model.model} icon="◎" />
                <Metric label="Macro F1" value={dashboard.model.macro_f1.toFixed(3)} note="Balanced class performance" icon="⌁" />
                <Metric label="Aspect categories" value={String(dashboard.aspects.length)} note={`${dashboard.analysis_scope.stage_9_training_reviews_processed.toLocaleString()} review sample`} icon="◇" />
              </div>
              <div className="dashboard-grid">
                <section className="panel chart-panel"><div className="panel-heading"><div><p className="eyebrow">STAGE 9 DEMONSTRATION SAMPLE</p><h2>Most discussed aspects</h2></div><span className="subtle-chip">Top 8</span></div>
                  {dashboard.aspects.slice(0, 8).map((aspect) => <Bar key={aspect.aspect} label={aspect.aspect} value={aspect.mentions} total={dashboard.aspects[0]?.mentions ?? 1} color="#4767df" />)}
                  <p className="chart-footnote">Aspect counts come from a stratified 50,000-review training demonstration sample, not the full dataset.</p>
                </section>
                <section className="panel quality-panel"><div className="panel-heading"><div><p className="eyebrow">MODEL QUALITY</p><h2>Held-out performance</h2></div><span className="quality-icon">↗</span></div>
                  <div className="quality-score">{(dashboard.model.accuracy * 100).toFixed(1)}<small>%</small></div><p className="muted">Logistic Regression test accuracy</p>
                  <div className="quality-line"><span>Macro F1</span><strong>{dashboard.model.macro_f1.toFixed(3)}</strong></div>
                  <div className="quality-line"><span>Test set size</span><strong>{dashboard.model.test_rows.toLocaleString()}</strong></div>
                  <div className="callout"><span>i</span><p>Metrics describe the saved evaluation set; aspect sentiment is rule-assisted and does not have aspect-level ground truth.</p></div>
                </section>
              </div>
              <section className="panel aspect-table-panel"><div className="panel-heading"><div><p className="eyebrow">CUSTOMER EXPERIENCE</p><h2>Aspect sentiment breakdown</h2></div></div>
                <div className="table-scroll"><table><thead><tr><th>Aspect</th><th>Mentions</th><th>Positive</th><th>Negative</th><th>Uncertain</th><th>Positive share</th></tr></thead><tbody>
                  {dashboard.aspects.map((aspect) => <tr key={aspect.aspect}><td><strong>{aspect.aspect}</strong></td><td>{aspect.mentions.toLocaleString()}</td><td className="positive-text">{aspect.positive.toLocaleString()}</td><td className="negative-text">{aspect.negative.toLocaleString()}</td><td>{aspect.uncertain.toLocaleString()}</td><td><span className="share-cell">{aspect.positive_percentage.toFixed(1)}% <span className="mini-track"><i style={{ width: `${aspect.positive_percentage}%` }} /></span></span></td></tr>)}
                </tbody></table></div>
              </section>
              {dashboard.limitations.length > 0 && <details className="limitations"><summary>Scope and limitations</summary><ul>{dashboard.limitations.map((item) => <li key={item}>{item}</li>)}</ul></details>}
            </> : !error && <div className="loading">Loading saved evaluation data…</div>}
          </div>}

          {page === "Review Analyzer" && <div className="fade-in">
            <div className="page-intro"><div><p className="eyebrow">SINGLE REVIEW</p><h1>Review analyzer</h1><p>Run a review through the trained sentiment model and inspect its strongest signals.</p></div></div>
            <form className="panel review-form" onSubmit={submitReview}><label htmlFor="review-input">Customer review</label><textarea id="review-input" value={review} onChange={(event) => setReview(event.target.value)} maxLength={20000} placeholder="Example: The battery lasts all day, but the screen quality is disappointing." /><div className="form-footer"><span>{review.length.toLocaleString()} / 20,000 characters</span><button className="primary-button" disabled={busy || !review.trim()}>{busy ? <><span className="spinner" /> Analyzing…</> : <>Analyze review <span>→</span></>}</button></div></form>
            {analysis && <AnalysisCard result={analysis} />}
          </div>}

          {page === "Batch Analysis" && <div className="fade-in">
            <div className="page-intro"><div><p className="eyebrow">BATCH WORKSPACE</p><h1>Batch analysis</h1><p>Upload a CSV, select the review column, and analyze up to {MAX_BATCH_ROWS.toLocaleString()} rows at a time.</p></div></div>
            <section className="panel upload-panel"><div className="upload-icon">↑</div><div><h2>Import review data</h2><p>CSV files with a header row are supported. Choose the column containing review text.</p><label className="secondary-button file-button">Choose CSV file<input type="file" accept=".csv,text/csv" onChange={loadCsv} /></label></div></section>
            {batchHeaders.length > 0 && <section className="panel batch-config"><div className="panel-heading"><div><p className="eyebrow">READY TO ANALYZE</p><h2>{filename}</h2></div><span className="subtle-chip">{batchRows.length.toLocaleString()} rows</span></div>
              {batchRows.length > MAX_BATCH_ROWS && <p className="warning">Only the first {MAX_BATCH_ROWS.toLocaleString()} rows will be analyzed.</p>}
              <div className="config-row"><label htmlFor="review-column">Review text column</label><select id="review-column" value={batchColumn} onChange={(event) => { setBatchColumn(Number(event.target.value)); setBatchResults([]); setBatchSummary(null); }}>{batchHeaders.map((header, index) => <option value={index} key={`${header}-${index}`}>{header}</option>)}</select><button className="primary-button" onClick={runBatch} disabled={busy}>{busy ? <><span className="spinner" /> Analyzing…</> : <>Analyze batch <span>→</span></>}</button></div>
            </section>}
            {batchSummary && <><div className="batch-summary"><Metric label="Reviews analyzed" value={batchSummary.review_count.toLocaleString()} note={batchSummary.scope} icon="▤" /><Metric label="Positive" value={String(batchCounts.Positive ?? 0)} note="Predicted positive" icon="↑" /><Metric label="Negative" value={String(batchCounts.Negative ?? 0)} note="Predicted negative" icon="↓" /><Metric label="Uncertain" value={String(batchCounts.Uncertain ?? 0)} note="Lower confidence" icon="◌" /></div>
              <section className="panel batch-results"><div className="panel-heading"><div><p className="eyebrow">ANALYSIS OUTPUT</p><h2>Review results</h2></div><button className="secondary-button" onClick={downloadBatch}>Download CSV ↓</button></div>
                <div className="table-scroll"><table><thead><tr><th>Review</th><th>Sentiment</th><th>Confidence</th><th>Detected aspects</th></tr></thead><tbody>
                  {batchResults.map((item, index) => <tr key={index}><td className="review-cell">{item.review || <span className="muted">Empty row</span>}</td><td><SentimentTag value={item.sentiment} /></td><td>{(item.confidence * 100).toFixed(1)}%</td><td>{item.aspects.map((aspect) => aspect.aspect).join(", ") || "—"}</td></tr>)}
                </tbody></table></div>
              </section>
            </>}
          </div>}

          {page === "AI Insights" && <div className="fade-in">
            <div className="page-intro"><div><p className="eyebrow">GEMINI QUERY LAYER</p><h1>AI insights</h1><p>Ask questions about saved evaluation results or your latest analyzed batch.</p></div></div>
            <div className="insights-layout"><section className="panel insights-form"><div className="ai-orb">✧</div><p className="eyebrow">GEMINI</p><h2>Explore the evidence</h2><p className="muted">Answers are grounded in the saved project summary or the current batch. Gemini does not classify the reviews.</p>
              {batchSummary && <div className="batch-context">Using your latest batch <strong>{batchSummary.review_count.toLocaleString()} reviews</strong></div>}
              <form onSubmit={askInsights}><label htmlFor="insights-question">Your question</label><textarea id="insights-question" value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={4000} placeholder="Which aspects have the highest negative sentiment?" /><button className="primary-button" disabled={busy || !question.trim()}>{busy ? <><span className="spinner" /> Thinking…</> : <>Ask Gemini <span>→</span></>}</button></form>
            </section><section className="panel answer-panel"><div className="panel-heading"><div><p className="eyebrow">RESPONSE</p><h2>Insight</h2></div><span className="ai-badge">✧ AI</span></div>{answer ? <p className="answer-text">{answer}</p> : <div className="empty-answer"><span>✧</span><p>Your grounded summary will appear here.</p></div>}</section></div>
            <p className="privacy-note">Gemini receives only the question and structured analysis summary. Configure <code>GEMINI_API_KEY</code> on the backend to enable responses.</p>
          </div>}
        </div>
      </section>
    </main>
  );
}

function Metric({ label, value, note, icon }: { label: string; value: string; note: string; icon: string }) {
  return <div className="metric-card"><div className="metric-top"><span>{label}</span><i>{icon}</i></div><strong>{value}</strong><small>{note}</small></div>;
}

function csvCell(value: string) {
  return `"${value.replaceAll('"', '""')}"`;
}
