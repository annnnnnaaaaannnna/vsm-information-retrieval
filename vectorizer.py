"""TF-IDF vectorizer and cosine similarity.

Maintains backward compatibility with the original flat-file TF-IDF format:
    <doc_id> -> <term>: <value>, <term>: <value>, ...
"""

import math
import os
from collections import defaultdict
from indexer import InvertedIndex


class TFIDFVectorizer:
    """Computes/stores TF-IDF weights for corpus documents and query vectors."""

    def __init__(self, index: InvertedIndex, tfidf_file: str) -> None:
        self.index = index
        self.tfidf_file = tfidf_file
        self.N: int = len(index.filenames)
        self.idf: dict[str, float] = {}
        self.tfidf: dict[int, dict[str, float]] = defaultdict(dict)

    def compute_or_load(self) -> None:
        """Compute TF-IDF from scratch if file missing; otherwise load from file."""
        self.N = len(self.index.filenames)  # refresh in case index was built after init
        self._compute_idf()
        if not os.path.exists(self.tfidf_file):
            self._compute_tfidf()
            self._save_to_file()
        else:
            self._load_from_file()

    def _compute_idf(self) -> None:
        for term in self.index.dictionary:
            df = self.index.doc_freq.get(term, 0)
            if df > 0 and self.N > 0:
                self.idf[term] = math.log(self.N / df, 10)
            else:
                self.idf[term] = 0.0

    def _compute_tfidf(self) -> None:
        for doc_id in self.index.filenames:
            for term in self.index.dictionary:
                if (term in self.index.index
                        and doc_id in self.index.index[term]):
                    tf = float(self.index.index[term][doc_id])
                    self.tfidf[doc_id][term] = tf * self.idf.get(term, 0.0)
                else:
                    self.tfidf[doc_id][term] = 0.0

    def _save_to_file(self) -> None:
        with open(self.tfidf_file, 'w', encoding='utf-8') as fh:
            for doc_id in self.index.filenames:
                fh.write(f'{doc_id} -> ')
                entries = [f'{term}: {self.tfidf[doc_id][term]}'
                           for term in self.index.dictionary
                           if self.tfidf[doc_id].get(term, 0.0) != 0.0]
                fh.write(', '.join(entries))
                fh.write('\n')

    def _load_from_file(self) -> None:
        with open(self.tfidf_file, 'r', encoding='utf-8', errors='ignore') as fh:
            for line in fh:
                line = line.strip()
                if ' -> ' not in line:
                    continue
                doc_str, terms_part = line.split(' -> ', 1)
                try:
                    doc_id = int(doc_str)
                except ValueError:
                    continue
                self.tfidf[doc_id] = {}
                if not terms_part:
                    continue
                for pair in terms_part.split(','):
                    pair = pair.strip()
                    if ': ' not in pair:
                        continue
                    tname, val = pair.split(': ', 1)
                    try:
                        self.tfidf[doc_id][tname.strip()] = float(val.strip())
                    except ValueError:
                        continue

    @staticmethod
    def cosine_similarity(vec_a: dict[str, float],
                          vec_b: dict[str, float]) -> float:
        """Compute cosine similarity between two sparse TF-IDF vectors."""
        common = set(vec_a) & set(vec_b)
        dot = sum(vec_a[t] * vec_b[t] for t in common)
        norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
        norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def vectorize_query(self, terms: list[str]) -> dict[str, float]:
        """Convert preprocessed query tokens into a TF-IDF weighted vector."""
        tf: dict[str, float] = {}
        for t in terms:
            tf[t] = tf.get(t, 0.0) + 1.0
        return {t: f * self.idf.get(t, 0.0) for t, f in tf.items()
                if self.idf.get(t, 0.0) != 0.0}
