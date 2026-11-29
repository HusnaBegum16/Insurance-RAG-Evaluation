
import json
import os
import pandas as pd

from config import (
    GOLDEN_DATASET_PATH,
    RESULTS_PATH,
    EVALUATION_K
)

from app.rag_pipeline import run_rag

from evaluation.retrieval_metrics import (
    calculate_retrieval_metrics
)

from evaluation.ragas_evaluator import (
    evaluate_with_ragas
)


# --------------------------------------------------
# 1. Load Golden Dataset
# --------------------------------------------------

def load_golden_dataset():

    with open(
        GOLDEN_DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# --------------------------------------------------
# 2. Run Complete Evaluation
# --------------------------------------------------

def run_evaluation():

    print("\n========== INSURANCE RAG EVALUATION ==========")

    # Create results directory if missing
    os.makedirs(RESULTS_PATH, exist_ok=True)

    # Load golden dataset
    print("\nLoading golden dataset...")

    golden_data = load_golden_dataset()

    print("Total questions:", len(golden_data))

    retrieval_results = []
    ragas_data = []

    # Process every question
    print("\nRunning RAG evaluation...")

    for index, item in enumerate(golden_data, start=1):

        question = item["question"]

        print(f"\nQuestion {index}: {question}")

        # Generate RAG response
        result = run_rag(question)

        retrieved_ids = result["retrieved_ids"]

        answer = result["answer"]

        contexts = result["contexts"]

        # ------------------------------------------
        # 3. Retrieval Evaluation
        # ------------------------------------------

        for k in EVALUATION_K:

            metrics = calculate_retrieval_metrics(
                relevant_ids=item["relevant_chunk_ids"],
                retrieved_ids=retrieved_ids,
                k=k
            )

            retrieval_results.append({
                "question": question,
                "k": k,
                **metrics
            })

        # ------------------------------------------
        # 4. Prepare RAGAS Evaluation Data
        # ------------------------------------------

        ragas_data.append({
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": item["reference_answer"],
            "reference_contexts": item["reference_contexts"]
        })

    # ----------------------------------------------
    # 5. Save Retrieval Results
    # ----------------------------------------------

    print("\nCalculating retrieval metrics...")

    retrieval_df = pd.DataFrame(retrieval_results)

    retrieval_file = os.path.join(
        RESULTS_PATH,
        "retrieval_results.csv"
    )

    retrieval_df.to_csv(
        retrieval_file,
        index=False
    )

    print("Retrieval results saved:", retrieval_file)

    # ----------------------------------------------
    # 6. Run RAGAS Evaluation
    # ----------------------------------------------

    print("\nCalculating RAGAS metrics...")

    generation_df = evaluate_with_ragas(ragas_data)

    generation_file = os.path.join(
        RESULTS_PATH,
        "generation_results.csv"
    )

    generation_df.to_csv(
        generation_file,
        index=False
    )

    print("Generation results saved:", generation_file)

    # ----------------------------------------------
    # 7. Calculate Average Scores
    # ----------------------------------------------

    summary = {
        "total_questions": len(golden_data),
        "retrieval_metrics": {},
        "generation_metrics": {}
    }

    for column in retrieval_df.columns:

        if column not in ["question", "k"]:

            summary["retrieval_metrics"][column] = {
                str(k): float(score)
                for k, score in (
                    retrieval_df.groupby("k")[column]
                    .mean()
                    .items()
                )
            }

    for column in generation_df.columns:

        if pd.api.types.is_numeric_dtype(generation_df[column]):

            summary["generation_metrics"][column] = float(
                generation_df[column].mean()
            )

    # ----------------------------------------------
    # 8. Save Evaluation Summary
    # ----------------------------------------------

    summary_file = os.path.join(
        RESULTS_PATH,
        "evaluation_summary.json"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== EVALUATION COMPLETED ==========")

    print("\nTotal questions evaluated:", len(golden_data))

    print("\nResults saved in:", RESULTS_PATH)

    print("\nGenerated files:")
    print("1. retrieval_results.csv")
    print("2. generation_results.csv")
    print("3. evaluation_summary.json")


# --------------------------------------------------
# 9. Execute Evaluation
# --------------------------------------------------

if __name__ == "__main__":

    run_evaluation()
