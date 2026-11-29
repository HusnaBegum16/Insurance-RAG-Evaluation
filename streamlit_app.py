
import streamlit as st
import pandas as pd
import json

from app.rag_pipeline import run_rag

st.set_page_config(
    page_title="Insurance RAG Evaluation",
    page_icon="📄",
    layout="wide"
)

st.title("Insurance RAG Evaluation System")

tab1, tab2, tab3 = st.tabs([
    "Ask Questions",
    "Retrieval Evaluation",
    "Generation Evaluation"
])

with tab1:

    st.header("Ask Insurance Questions")

    question = st.text_input(
        "Enter your question"
    )

    if st.button("Get Answer") and question:

        with st.spinner("Generating answer..."):

            result = run_rag(question)

        st.subheader("Generated Answer")
        st.write(result["answer"])

        st.subheader("Retrieved Contexts")

        for i, context in enumerate(result["contexts"]):

            st.write(f"Context {i + 1}")
            st.write(context)

with tab2:

    st.header("Retrieval Evaluation Results")

    try:

        df = pd.read_csv(
            "results/retrieval_results.csv"
        )

        st.dataframe(df, use_container_width=True)

    except FileNotFoundError:

        st.info("Run the evaluation first.")

with tab3:

    st.header("Generation Evaluation Results")

    try:

        df = pd.read_csv(
            "results/generation_results.csv"
        )

        st.dataframe(df, use_container_width=True)

    except FileNotFoundError:

        st.info("Run the evaluation first.")
