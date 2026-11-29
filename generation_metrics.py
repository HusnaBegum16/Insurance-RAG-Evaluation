
def calculate_basic_generation_metrics(
    answer,
    reference_answer
):
    """
    Calculate basic text similarity metrics.
    These are supplementary metrics, not replacements
    for the RAGAS evaluation metrics.
    """

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer()

    try:
        vectors = vectorizer.fit_transform(
            [answer, reference_answer]
        )

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

    except ValueError:
        similarity = 0.0

    return {
        "answer_semantic_similarity_baseline": float(similarity)
    }
