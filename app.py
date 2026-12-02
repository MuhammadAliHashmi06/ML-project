import os
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from gemini_llm import ask_review_question_with_status
from review_analyzer import ReviewAnalyzer


MAX_BATCH_ROWS = 5000


st.set_page_config(
    page_title="Amazon Review Intelligence System",
    page_icon=":shopping_cart:",
    layout="wide",
)


@st.cache_resource
def get_analyzer():
    return ReviewAnalyzer()


def inject_professional_css():
    st.markdown(
        """
        <style>
        :root {
            --navy: #0F2747;
            --blue: #1F4E79;
            --accent: #2A7F9E;
            --background: #F4F7FA;
            --card: #FFFFFF;
            --text: #17212B;
            --secondary-text: #5B6770;
            --border: #D9E1E8;
            --success: #2E7D32;
            --warning: #B7791F;
            --error: #C62828;
        }

        html, body, [class*="css"] {
            font-family: "Segoe UI", Arial, sans-serif;
            color: var(--text);
        }

        .stApp {
            background: var(--background);
        }

        [data-testid="stHeader"] {
            background: rgba(244, 247, 250, 0.92);
        }

        [data-testid="stSidebar"] {
            background: var(--navy);
            border-right: 1px solid #091B33;
        }

        [data-testid="stSidebar"] * {
            color: #FFFFFF;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 6px;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            min-height: 44px;
            padding: 10px 12px;
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 6px;
            background: rgba(255,255,255,0.04);
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            border-color: #72A9C1;
            background: #1A3B60;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #DCE8F2;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            color: var(--navy);
            letter-spacing: -0.02em;
        }

        h1 {
            font-size: 34px !important;
            font-weight: 700 !important;
        }

        h2, [data-testid="stHeader"] h2 {
            font-size: 24px !important;
            font-weight: 700 !important;
        }

        h3 {
            font-size: 20px !important;
            font-weight: 650 !important;
        }

        p, label, [data-testid="stText"] {
            font-size: 16px;
        }

        [data-testid="stCaptionContainer"] {
            font-size: 14px;
            color: var(--secondary-text);
        }

        .app-header {
            margin: 0 0 1.5rem 0;
            padding: 1.25rem 1.35rem;
            border-left: 5px solid var(--accent);
            border-radius: 6px;
            background: var(--card);
            border-top: 1px solid var(--border);
            border-right: 1px solid var(--border);
            border-bottom: 1px solid var(--border);
        }

        .app-header h1 {
            margin: 0 0 0.25rem 0;
        }

        .app-header p {
            margin: 0;
            color: var(--secondary-text);
            font-size: 17px;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(15, 39, 71, 0.05);
        }

        [data-testid="stForm"] {
            border: 1px solid var(--border);
            border-radius: 8px;
            background: var(--card);
        }

        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--border);
            border-radius: 6px;
            overflow: hidden;
        }

        [data-testid="stDataFrame"] * {
            font-size: 14px;
        }

        [data-testid="stMetric"] {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px 18px;
        }

        [data-testid="stMetricLabel"] {
            font-size: 15px;
            color: var(--secondary-text);
        }

        [data-testid="stMetricValue"] {
            font-size: 32px;
            color: var(--navy);
        }

        .stButton > button,
        [data-testid="stDownloadButton"] > button {
            min-height: 46px;
            border: 1px solid var(--blue);
            border-radius: 6px;
            background: var(--blue);
            color: #FFFFFF;
            font-size: 16px;
            font-weight: 650;
        }

        .stButton > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            border-color: var(--navy);
            background: var(--navy);
            color: #FFFFFF;
        }

        .stTextArea textarea,
        .stTextInput input,
        [data-baseweb="select"] > div,
        [data-testid="stFileUploader"] {
            border-radius: 6px;
            border-color: var(--border);
            font-size: 16px;
        }

        [data-testid="stFileUploader"] {
            background: var(--card);
        }

        [data-testid="stProgress"] > div > div {
            background: var(--accent);
        }

        [data-testid="stAlert"] {
            border-radius: 6px;
            font-size: 16px;
        }

        .prediction-card {
            padding: 20px;
            border: 1px solid var(--border);
            border-radius: 8px;
            background: #FFFFFF;
            min-height: 126px;
        }

        .prediction-card .label {
            color: var(--secondary-text);
            font-size: 15px;
            font-weight: 600;
            margin-bottom: 8px;
        }

        .prediction-card .value {
            font-size: 34px;
            font-weight: 750;
            line-height: 1.1;
        }

        .prediction-positive {
            border-top: 5px solid var(--success);
        }

        .prediction-positive .value {
            color: var(--success);
        }

        .prediction-negative {
            border-top: 5px solid var(--error);
        }

        .prediction-negative .value {
            color: var(--error);
        }

        .prediction-neutral {
            border-top: 5px solid #6B7785;
        }

        .prediction-neutral .value {
            color: #6B7785;
        }

        .confidence-card {
            padding: 20px;
            border: 1px solid var(--border);
            border-radius: 8px;
            background: #FFFFFF;
            min-height: 126px;
        }

        .confidence-card .label {
            color: var(--secondary-text);
            font-size: 15px;
            font-weight: 600;
            margin-bottom: 8px;
        }

        .confidence-card .value {
            font-size: 34px;
            font-weight: 750;
            color: var(--navy);
        }

        .confidence-track {
            height: 8px;
            margin-top: 12px;
            border-radius: 4px;
            background: #E8EEF3;
            overflow: hidden;
        }

        .confidence-fill {
            height: 100%;
            background: var(--accent);
        }

        .aspect-row {
            display: grid;
            grid-template-columns: 1fr auto;
            align-items: center;
            gap: 16px;
            padding: 12px 14px;
            margin-bottom: 8px;
            border: 1px solid var(--border);
            border-radius: 6px;
            background: #FFFFFF;
            font-size: 16px;
        }

        .aspect-badge {
            min-width: 92px;
            text-align: center;
            padding: 6px 10px;
            border-radius: 5px;
            font-size: 14px;
            font-weight: 700;
        }

        .aspect-positive {
            color: var(--success);
            background: #EDF5EE;
        }

        .aspect-negative {
            color: var(--error);
            background: #FBECEC;
        }

        .aspect-neutral {
            color: #586573;
            background: #EEF1F4;
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 1rem;
            }
            h1 {
                font-size: 28px !important;
            }
            h2 {
                font-size: 22px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header():
    st.markdown(
        """
        <div class="app-header">
            <h1>Amazon Review Sentiment Analysis</h1>
            <p>Machine Learning Based Customer Review Analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


inject_professional_css()


def sentiment_color(sentiment):
    if sentiment == "Positive":
        return "green"
    if sentiment == "Negative":
        return "red"
    return "gray"


def build_batch_summary(batch_results):
    sentiment_counts = Counter(
        row["sentiment"] for row in batch_results
    )
    aspect_counts = Counter()
    aspect_sentiments = {}

    for row in batch_results:
        for aspect in row["aspects"]:
            name = aspect["aspect"]
            aspect_counts[name] += 1
            if name not in aspect_sentiments:
                aspect_sentiments[name] = Counter()
            aspect_sentiments[name][aspect["sentiment"]] += 1

    aspects = {}
    for name, mention_count in aspect_counts.items():
        sentiment_counts_for_aspect = aspect_sentiments[name]
        aspects[name] = {
            "mentions": mention_count,
            "positive": sentiment_counts_for_aspect["Positive"],
            "negative": sentiment_counts_for_aspect["Negative"],
            "uncertain": sentiment_counts_for_aspect["Uncertain"],
        }

    confidences = [
        row["confidence"] for row in batch_results
        if row["confidence"] is not None
    ]
    return {
        "scope": "Current uploaded batch",
        "review_count": len(batch_results),
        "overall_sentiment": dict(sentiment_counts),
        "mean_overall_confidence": (
            round(sum(confidences) / len(confidences), 4)
            if confidences else None
        ),
        "aspects": dict(sorted(aspects.items(), key=lambda item: (-item[1]["mentions"], item[0]))),
    }


def render_analysis(result):
    col1, col2 = st.columns(2)
    sentiment = result["sentiment"]
    if sentiment == "Positive":
        prediction_class = "prediction-positive"
    elif sentiment == "Negative":
        prediction_class = "prediction-negative"
    else:
        prediction_class = "prediction-neutral"

    with col1:
        st.markdown(
            f"""
            <div class="prediction-card {prediction_class}">
                <div class="label">PREDICTION</div>
                <div class="value">{sentiment}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        confidence = max(0.0, min(1.0, result["confidence"]))
        st.markdown(
            f"""
            <div class="confidence-card">
                <div class="label">CONFIDENCE</div>
                <div class="value">{confidence * 100:.1f}%</div>
                <div class="confidence-track">
                    <div class="confidence-fill" style="width:{confidence * 100:.1f}%"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if result.get("warning"):
        st.warning(result["warning"])

    with st.container(border=True):
        st.subheader("Explainability")
        if result["explanation"]:
            explanation_frame = pd.DataFrame(result["explanation"])
            st.dataframe(
                explanation_frame,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No influential features were detected.")

    with st.container(border=True):
        st.subheader("Aspect-Level Sentiment")
        if result["aspects"]:
            for aspect in result["aspects"]:
                aspect_sentiment = aspect["sentiment"]
                if aspect_sentiment == "Positive":
                    badge_class = "aspect-positive"
                elif aspect_sentiment == "Negative":
                    badge_class = "aspect-negative"
                else:
                    badge_class = "aspect-neutral"
                st.markdown(
                    f"""
                    <div class="aspect-row">
                        <div>{aspect['aspect']}</div>
                        <div class="aspect-badge {badge_class}">{aspect_sentiment}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No recognized aspects were detected in this review.")


try:
    analyzer = get_analyzer()
    artifact_error = None
except Exception as exc:
    analyzer = None
    artifact_error = str(exc)


render_page_header()

st.sidebar.markdown(
    """
    <div style="padding:4px 2px 14px 2px;">
        <div style="font-size:18px;font-weight:700;letter-spacing:.01em;">Project Navigation</div>
        <div style="font-size:14px;color:#C9D7E5;margin-top:4px;">Amazon Review Intelligence</div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Single Review",
        "Batch Analysis",
        "Analytics Dashboard",
        "Gemini Review Intelligence",
    ],
)

if artifact_error:
    st.error(f"Could not load the saved ML artifacts: {artifact_error}")


if page == "Single Review":
    st.header("Single Review Analysis")
    with st.container(border=True):
        review_text = st.text_area(
            "Enter a customer review",
            height=180,
            placeholder="The battery lasts all day, but the screen quality is disappointing.",
        )

        if st.button("Analyze Review", type="primary", use_container_width=True):
            if not review_text.strip():
                st.warning("Please enter a customer review.")
            elif analyzer is None:
                st.error("Analysis is unavailable because the saved artifacts could not be loaded.")
            else:
                try:
                    with st.spinner("Analyzing review..."):
                        result = analyzer.analyze(review_text)
                    st.session_state["last_single_result"] = result
                    render_analysis(result)
                except Exception as exc:
                    st.error(f"Review analysis failed: {exc}")


elif page == "Batch Analysis":
    st.header("Batch Analysis")
    with st.container(border=True):
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_frame = pd.read_csv(uploaded_file)
                if batch_frame.empty:
                    st.warning("The uploaded CSV is empty.")
                else:
                    column = st.selectbox(
                        "Select the review-text column",
                        batch_frame.columns,
                    )
                    st.caption(f"{len(batch_frame):,} rows detected.")
                    if len(batch_frame) > MAX_BATCH_ROWS:
                        st.warning(
                            f"Only the first {MAX_BATCH_ROWS:,} rows will be analyzed."
                        )

                    if st.button("Analyze Batch", type="primary", use_container_width=True):
                        if analyzer is None:
                            st.error("Analysis is unavailable because the saved artifacts could not be loaded.")
                        else:
                            texts = (
                                batch_frame[column]
                                .fillna("")
                                .astype(str)
                                .head(MAX_BATCH_ROWS)
                                .tolist()
                            )
                            progress = st.progress(0)
                            results = []
                            for index, text in enumerate(texts):
                                if text.strip():
                                    results.append(analyzer.analyze(text))
                                else:
                                    results.append(
                                        {
                                            "review": text,
                                            "sentiment": "Uncertain",
                                            "confidence": 0.0,
                                            "explanation": [],
                                            "aspects": [],
                                        }
                                    )
                                progress.progress((index + 1) / len(texts))

                            output = pd.DataFrame(
                                [
                                    {
                                        "review": result["review"],
                                        "sentiment": result["sentiment"],
                                        "confidence": round(result["confidence"], 4),
                                        "detected_aspects": "; ".join(
                                            [
                                                f"{aspect['aspect']} ({aspect['sentiment']})"
                                                for aspect in result["aspects"]
                                            ]
                                        ),
                                    }
                                    for result in results
                                ]
                            )
                            st.session_state["batch_output"] = output
                            st.session_state["batch_results"] = results
                            st.success(f"Analyzed {len(output):,} reviews.")
            except Exception as exc:
                st.error(f"Invalid CSV file: {exc}")

    if "batch_output" in st.session_state:
        st.dataframe(
            st.session_state["batch_output"],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download Results CSV",
            st.session_state["batch_output"].to_csv(index=False).encode("utf-8"),
            file_name="amazon_review_analysis.csv",
            mime="text/csv",
        )


elif page == "Analytics Dashboard":
    st.header("Analytics Dashboard")
    if "batch_output" not in st.session_state or "batch_results" not in st.session_state:
        st.info("Analyze a CSV batch to populate the dashboard.")
    else:
        output = st.session_state["batch_output"]
        results = st.session_state["batch_results"]

        sentiment_counts = output["sentiment"].value_counts()
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Sentiment Distribution")
            st.bar_chart(sentiment_counts)
        with col2:
            st.subheader("Confidence Distribution")
            fig, axis = plt.subplots(figsize=(6, 4))
            axis.hist(output["confidence"], bins=20, color="#4472C4", edgecolor="white")
            axis.set_xlabel("Confidence")
            axis.set_ylabel("Reviews")
            axis.grid(axis="y", alpha=0.25)
            st.pyplot(fig)

        aspect_counter = Counter()
        aspect_sentiment_counter = Counter()
        positive_aspects = Counter()
        negative_aspects = Counter()
        for result in results:
            for aspect in result["aspects"]:
                name = aspect["aspect"]
                sentiment = aspect["sentiment"]
                aspect_counter[name] += 1
                aspect_sentiment_counter[(name, sentiment)] += 1
                if sentiment == "Positive":
                    positive_aspects[name] += 1
                elif sentiment == "Negative":
                    negative_aspects[name] += 1

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Top Detected Aspects")
            top_aspects = pd.Series(dict(aspect_counter)).sort_values(ascending=False).head(12)
            st.bar_chart(top_aspects)
        with col2:
            st.subheader("Aspect Sentiment Distribution")
            aspect_rows = [
                {"aspect": name, "sentiment": sentiment, "count": count}
                for (name, sentiment), count in aspect_sentiment_counter.items()
            ]
            if aspect_rows:
                st.dataframe(
                    pd.DataFrame(aspect_rows),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No aspects detected.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Positive Aspects")
            st.dataframe(
                pd.Series(dict(positive_aspects), name="Positive mentions")
                .sort_values(ascending=False)
                .to_frame(),
                use_container_width=True,
            )
        with col2:
            st.subheader("Negative/Problematic Aspects")
            st.dataframe(
                pd.Series(dict(negative_aspects), name="Negative mentions")
                .sort_values(ascending=False)
                .to_frame(),
                use_container_width=True,
            )


elif page == "Gemini Review Intelligence":
    st.header("Gemini Review Intelligence")
    if "batch_results" not in st.session_state:
        st.info("For batch-specific insights, analyze a CSV batch first. You can also ask about the existing Stage 9 knowledge summary.")

    with st.container(border=True):
        st.subheader("AI-Powered Review Insights")
        question = st.text_area(
            "Ask a question about the analyzed reviews",
            height=100,
            placeholder="What aspect needs the most improvement?",
        )

        if st.button("Ask Gemini", type="primary", use_container_width=True):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                summary = None
                if "batch_results" in st.session_state:
                    summary = build_batch_summary(st.session_state["batch_results"])
                with st.spinner("Gemini is analyzing the structured summary..."):
                    answer, status = ask_review_question_with_status(question, summary)
                if status == "success":
                    st.markdown(
                        '<div style="margin-top:16px;padding:16px;border-left:4px solid #2A7F9E;background:#F7FAFC;border-radius:6px;"><strong>Gemini Insights</strong></div>',
                        unsafe_allow_html=True,
                    )
                    st.write(answer)
                else:
                    st.error(answer)
