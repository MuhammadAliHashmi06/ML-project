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
    with col1:
        st.subheader("Overall Sentiment")
        st.markdown(
            f"<h2 style='color:{sentiment_color(result['sentiment'])}'>{result['sentiment'].upper()}</h2>",
            unsafe_allow_html=True,
        )
    with col2:
        st.subheader("Confidence")
        st.metric("Model Confidence", f"{result['confidence'] * 100:.1f}%")

    if result.get("warning"):
        st.warning(result["warning"])

    st.subheader("Explanation")
    if result["explanation"]:
        explanation_frame = pd.DataFrame(result["explanation"])
        st.dataframe(
            explanation_frame,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No influential features were detected.")

    st.subheader("Aspect-Level Sentiment")
    if result["aspects"]:
        for aspect in result["aspects"]:
            aspect_col1, aspect_col2 = st.columns([2, 1])
            with aspect_col1:
                st.write(aspect["aspect"])
            with aspect_col2:
                st.markdown(
                    f"<b style='color:{sentiment_color(aspect['sentiment'])}'>{aspect['sentiment']}</b>",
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


st.title("Amazon Review Intelligence System")
st.caption("Machine Learning-Based Sentiment, Aspect Analysis & Gemini Insights")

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

                if st.button("Analyze Batch", type="primary"):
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

    question = st.text_area(
        "Ask a question about the analyzed reviews",
        height=100,
        placeholder="What aspect needs the most improvement?",
    )

    if st.button("Ask Gemini", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            summary = None
            if "batch_results" in st.session_state:
                summary = build_batch_summary(st.session_state["batch_results"])
            with st.spinner("Gemini is analyzing the structured summary..."):
                answer, status = ask_review_question_with_status(question, summary)
            if status == "success":
                st.success("Gemini answer")
                st.write(answer)
            else:
                st.error(answer)
