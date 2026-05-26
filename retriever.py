"""Retriever: processes queries and returns ranked document results."""

from config import DEFAULT_TOP_K
from preprocessing import TextPreprocessor
from vectorizer import TFIDFVectorizer


class Retriever:
    """Processes raw query text and returns ranked search results."""

    def __init__(self, preprocessor: TextPreprocessor,
                 vectorizer: TFIDFVectorizer) -> None:
        self.preprocessor = preprocessor
        self.vectorizer = vectorizer

    def search(self, query: str, top_k: int = DEFAULT_TOP_K
               ) -> list[tuple[int, float]]:
        """Search for documents matching the query.

        Args:
            query: Raw query string.
            top_k: Number of top results to return.

        Returns:
            List of (doc_id, cosine_similarity_score) sorted descending.
        """
        terms = self.preprocessor.preprocess(query)
        query_vec = self.vectorizer.vectorize_query(terms)

        if not query_vec:
            return []

        scores: dict[int, float] = {}
        for doc_id, doc_vec in self.vectorizer.tfidf.items():
            scores[doc_id] = self.vectorizer.cosine_similarity(
                query_vec, doc_vec)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc, score) for doc, score in ranked[:top_k] if score > 0]

    def search_batch(self, queries: list[str],
                     top_k: int = DEFAULT_TOP_K
                     ) -> dict[str, list[tuple[int, float]]]:
        """Run multiple queries and return results indexed by query text.

        Args:
            queries: List of raw query strings.
            top_k: Number of top results per query.

        Returns:
            Dict mapping query_text -> [(doc_id, score), ...].
        """
        return {q: self.search(q, top_k) for q in queries}
