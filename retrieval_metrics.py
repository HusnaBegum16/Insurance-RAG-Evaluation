
# ==========================================================
# INSURANCE RAG - RETRIEVAL EVALUATION METRICS
# ==========================================================

import pandas as pd


# ----------------------------------------------------------
# 1. Calculate Precision@K
# ----------------------------------------------------------

def precision_at_k(retrieved_ids, relevant_ids, k=5):

    if k <= 0:
        return 0.0

    retrieved = retrieved_ids[:k]

    relevant = set(relevant_ids)

    hits = [
        doc_id for doc_id in retrieved
        if doc_id in relevant
    ]

    precision = len(hits) / k

    return precision


# ----------------------------------------------------------
# 2. Calculate Recall@K
# ----------------------------------------------------------

def recall_at_k(retrieved_ids, relevant_ids, k=5):

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = retrieved_ids[:k]

    hits = [
        doc_id for doc_id in retrieved
        if doc_id in relevant
    ]

    recall = len(set(hits)) / len(relevant)

    return recall


# ----------------------------------------------------------
# 3. Calculate HitRate@K
# ----------------------------------------------------------

def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):

    retrieved = retrieved_ids[:k]

    relevant = set(relevant_ids)

    for doc_id in retrieved:

        if doc_id in relevant:
            return 1.0

    return 0.0


# ----------------------------------------------------------
# 4. Calculate Mean Reciprocal Rank (MRR@K)
# ----------------------------------------------------------

def mrr_at_k(retrieved_ids, relevant_ids, k=5):

    retrieved = retrieved_ids[:k]

    relevant = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved, start=1):

        if doc_id in relevant:

            return 1.0 / rank

    return 0.0


# ----------------------------------------------------------
# 5. Calculate All Retrieval Metrics
# ----------------------------------------------------------

def calculate_retrieval_metrics(
    retrieved_ids,
    relevant_ids,
    k=5
):

    precision = precision_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    recall = recall_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    hit_rate = hit_rate_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    mrr = mrr_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    return {

        "precision@k": precision,

        "recall@k": recall,

        "hit_rate@k": hit_rate,

        "mrr@k": mrr

    }


# ----------------------------------------------------------
# 6. Evaluate Multiple K Values
# ----------------------------------------------------------

def evaluate_multiple_k(
    retrieved_ids,
    relevant_ids,
    k_values=None
):

    if k_values is None:
        k_values = [3, 5, 10]

    results = []

    for k in k_values:

        metrics = calculate_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=k
        )

        metrics["k"] = k

        results.append(metrics)

    return pd.DataFrame(results)


# ----------------------------------------------------------
# 7. Calculate Average Retrieval Scores
# ----------------------------------------------------------

def calculate_average_retrieval_scores(results_df):

    metric_columns = [
        "precision@k",
        "recall@k",
        "hit_rate@k",
        "mrr@k"
    ]

    available_columns = [
        col for col in metric_columns
        if col in results_df.columns
    ]

    if results_df.empty or not available_columns:
        return {}

    return (
        results_df
        .groupby("k")[available_columns]
        .mean()
        .to_dict()
    )


# ----------------------------------------------------------
# 8. Test Retrieval Metrics Independently
# ----------------------------------------------------------

if __name__ == "__main__":

    # Example retrieved chunks
    retrieved_ids = [
        "chunk_0001_000001",
        "chunk_0002_000004",
        "chunk_0003_000008",
        "chunk_0004_000011",
        "chunk_0001_000002"
    ]

    # Example relevant chunks
    relevant_ids = [
        "chunk_0001_000001",
        "chunk_0003_000008",
        "chunk_0004_000011"
    ]

    print("\n====================================")
    print("INSURANCE RAG RETRIEVAL EVALUATION")
    print("====================================")

    # Calculate metrics for K = 5
    metrics = calculate_retrieval_metrics(
        retrieved_ids,
        relevant_ids,
        k=5
    )

    print("\nRetrieval Metrics (K=5):")

    for metric, score in metrics.items():

        print(f"{metric}: {score:.4f}")

    # Evaluate multiple K values
    print("\nMultiple K Evaluation:")

    results = evaluate_multiple_k(
        retrieved_ids,
        relevant_ids,
        k_values=[3, 5, 10]
    )

    print(results.to_string(index=False))

    print("\n====================================")
    print("EVALUATION COMPLETED")
    print("====================================")
