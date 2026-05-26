"""Evaluation module: build queries/qrels and compute IR metrics.

QrelsBuilder auto-generates test queries and relevance judgments from
the predefined topic clusters in config.py.

Evaluator computes P@K, Recall@K, AP, MAP, and NDCG@K with pure Python.
"""

import os
import math
import logging
from config import TOPIC_CLUSTERS, CROSS_TOPIC_QUERIES

logger = logging.getLogger('vsm.eval')


class QrelsBuilder:
    """Auto-builds queries.txt and qrels.txt from topic cluster definitions."""

    @classmethod
    def build(cls, queries_path: str, qrels_path: str) -> None:
        """Generate query and qrels files if they don't exist."""
        os.makedirs(os.path.dirname(queries_path), exist_ok=True)

        queries: dict[str, str] = {}
        qrels: dict[str, dict[int, int]] = {}
        qid = 1

        # Single-topic queries
        for _topic_name, cluster in TOPIC_CLUSTERS.items():
            for query_text in cluster["queries"]:
                qid_str = f"Q{qid}"
                queries[qid_str] = query_text
                qrels[qid_str] = {doc: 1 for doc in cluster["docs"]}
                qid += 1

        # Cross-topic queries
        for item in CROSS_TOPIC_QUERIES:
            qid_str = f"Q{qid}"
            queries[qid_str] = item["query"]
            qrels[qid_str] = {doc: 1 for doc in item["docs"]}
            qid += 1

        # Write queries.txt
        with open(queries_path, 'w', encoding='utf-8') as f:
            for qid_str, qtext in queries.items():
                f.write(f"{qid_str}\t{qtext}\n")

        # Write qrels.txt
        with open(qrels_path, 'w', encoding='utf-8') as f:
            for qid_str, rels in qrels.items():
                for doc_id, rel in rels.items():
                    f.write(f"{qid_str}\t{doc_id}\t{rel}\n")

        logger.info("Built %d queries and qrels to %s", len(queries), qrels_path)

    @staticmethod
    def load_queries(path: str) -> dict[str, str]:
        """Load queries from tab-separated file."""
        queries: dict[str, str] = {}
        if not os.path.exists(path):
            return queries
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if '\t' not in line:
                    continue
                qid, text = line.split('\t', 1)
                queries[qid] = text
        return queries

    @staticmethod
    def load_qrels(path: str) -> dict[str, dict[int, int]]:
        """Load qrels from tab-separated file: qid \t doc_id \t relevance."""
        qrels: dict[str, dict[int, int]] = {}
        if not os.path.exists(path):
            return qrels
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 3:
                    continue
                qid, doc_id_str, rel_str = parts[0], parts[1], parts[2]
                qrels.setdefault(qid, {})[int(doc_id_str)] = int(rel_str)
        return qrels


class Evaluator:
    """Computes IR evaluation metrics for retrieval results."""

    def __init__(self, qrels: dict[str, dict[int, int]]) -> None:
        self.qrels = qrels

    def evaluate_all(
        self, queries: dict[str, str], retriever,
        k_values: list[int] = None
    ) -> tuple[dict, dict]:
        """Run all queries, compute per-query and macro-average metrics.

        Args:
            queries: dict of query_id -> query_text.
            retriever: Retriever instance with .search(query, top_k).
            k_values: list of K values for P@K, R@K, NDCG@K.

        Returns:
            (metrics_by_query, macro_averages)
        """
        if k_values is None:
            k_values = [1, 3, 5, 10]

        max_k = max(k_values)
        all_metrics: dict[str, dict[str, float]] = {}

        for qid, qtext in queries.items():
            results = retriever.search(qtext, top_k=max_k)
            relevant = set(self.qrels.get(qid, {}).keys())
            retrieved_ids = [doc for doc, _ in results]
            all_metrics[qid] = self._compute_metrics(
                relevant, retrieved_ids, k_values)

        # Macro-average
        num_q = len(all_metrics)
        averages: dict[str, float] = {}
        if num_q > 0:
            metric_names = list(list(all_metrics.values())[0].keys())
            for mname in metric_names:
                values = [m[mname] for m in all_metrics.values()]
                averages[mname] = sum(values) / num_q
            # MAP = macro-average of per-query AP
            averages['MAP'] = averages.get('AP', 0.0)

        return all_metrics, averages

    def _compute_metrics(
        self, relevant: set[int], retrieved: list[int],
        k_values: list[int]
    ) -> dict[str, float]:
        """Compute all metrics for one query."""
        metrics: dict[str, float] = {}

        for k in k_values:
            metrics[f"P@{k}"] = self._precision_at_k(relevant, retrieved, k)
            metrics[f"R@{k}"] = self._recall_at_k(relevant, retrieved, k)
            metrics[f"NDCG@{k}"] = self._ndcg_at_k(relevant, retrieved, k)

        metrics["AP"] = self._average_precision(relevant, retrieved)
        return metrics

    @staticmethod
    def _precision_at_k(relevant: set[int], retrieved: list[int], k: int) -> float:
        top_k = retrieved[:k]
        if not top_k:
            return 0.0
        return len(set(top_k) & relevant) / k

    @staticmethod
    def _recall_at_k(relevant: set[int], retrieved: list[int], k: int) -> float:
        if not relevant:
            return 0.0
        top_k = retrieved[:k]
        return len(set(top_k) & relevant) / len(relevant)

    @staticmethod
    def _average_precision(relevant: set[int], retrieved: list[int]) -> float:
        if not relevant:
            return 0.0
        hits = 0
        ap_sum = 0.0
        for i, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                hits += 1
                ap_sum += hits / i
        return ap_sum / len(relevant) if hits > 0 else 0.0

    @staticmethod
    def _ndcg_at_k(relevant: set[int], retrieved: list[int], k: int) -> float:
        """NDCG@K with binary relevance (0/1)."""
        top_k = retrieved[:k]
        if not top_k:
            return 0.0

        # DCG
        dcg = 0.0
        for i, doc_id in enumerate(top_k, start=1):
            if doc_id in relevant:
                dcg += 1.0 / math.log2(i + 1)

        # IDCG (ideal: all relevant docs at the top)
        n_rel = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel + 1))

        return dcg / idcg if idcg > 0 else 0.0
