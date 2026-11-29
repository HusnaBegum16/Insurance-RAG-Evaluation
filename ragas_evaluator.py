
# ==========================================================
# INSURANCE RAG - RAGAS EVALUATION
# ==========================================================

from datasets import Dataset
from ragas import evaluate

from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
    AnswerCorrectness,
    SemanticSimilarity
)


# ----------------------------------------------------------
# 1. Evaluate RAG System Using RAGAS
# ----------------------------------------------------------

def evaluate_with_ragas(evaluation_data):

    print("\nStarting RAGAS evaluation...")

    # Convert evaluation data into Dataset
    dataset = Dataset.from_list(evaluation_data)

    # Define evaluation metrics
    metrics = [
        ContextPrecision(),
        ContextRecall(),
        Faithfulness(),
        AnswerRelevancy(),
        AnswerCorrectness(),
        SemanticSimilarity()
    ]

    # Run evaluation
    results = evaluate(
        dataset=dataset,
        metrics=metrics
    )

    # Convert results into Pandas DataFrame
    results_df = results.to_pandas()

    print("\nRAGAS evaluation completed!")

    return results_df
