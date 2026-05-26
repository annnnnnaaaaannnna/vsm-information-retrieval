"""Stemming comparison experiment.

Runs both stemmed and non-stemmed VSM engines against the same
queries and qrels, producing side-by-side metrics for comparison.
"""

import logging
from app import VSMEngine
from evaluation import Evaluator

logger = logging.getLogger('vsm.experiment')


class StemmingExperiment:
    """Compares retrieval performance with and without Porter stemming."""

    def __init__(self, corpus_dir: str) -> None:
        self.corpus_dir = corpus_dir

    def run(self, queries: dict[str, str],
            qrels: dict[str, dict[int, int]],
            k_values: list[int] = None
            ) -> tuple[list[dict], bool]:
        """Run the stemming comparison experiment.

        Args:
            queries: dict of query_id -> query_text.
            qrels: dict of query_id -> {doc_id: relevance}.
            k_values: list of K values for metrics.

        Returns:
            (comparison_table, stemming_wins) where comparison_table is
            a list of dicts with keys: metric, stem, nostem, delta.
        """
        if k_values is None:
            k_values = [1, 3, 5, 10]

        logger.info("Initializing stemmed engine...")
        stem_engine = VSMEngine(use_stemming=True)

        logger.info("Initializing non-stemmed engine...")
        nostem_engine = VSMEngine(use_stemming=False)

        evaluator_stem = Evaluator(qrels)
        evaluator_nostem = Evaluator(qrels)

        max_k = max(k_values)
        logger.info("Running evaluation on %d queries...", len(queries))

        _, stem_avgs = evaluator_stem.evaluate_all(
            queries, stem_engine.retriever, k_values)
        _, nostem_avgs = evaluator_nostem.evaluate_all(
            queries, nostem_engine.retriever, k_values)

        comparison = self._build_comparison(stem_avgs, nostem_avgs)
        stemming_wins = sum(1 for r in comparison if r['delta'] > 0)\
                        > len(comparison) / 2

        logger.info("Experiment complete — stemming_wins=%s", stemming_wins)
        return comparison, stemming_wins

    @staticmethod
    def _build_comparison(stem: dict[str, float],
                          nostem: dict[str, float]) -> list[dict]:
        """Build a list-of-dicts comparison table from metric dicts."""
        rows = []
        for metric in sorted(stem.keys()):
            s_val = stem[metric]
            n_val = nostem.get(metric, 0.0)
            rows.append({
                'metric': metric,
                'stem': s_val,
                'nostem': n_val,
                'delta': s_val - n_val,
            })
        return rows
