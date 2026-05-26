"""Inverted index builder and loader.

Maintains backward compatibility with the original flat-file index format:
    <line_no> - <term> -> (<doc_id>: <freq>), (<doc_id>: <freq>), ...
"""

import os
import re
from preprocessing import TextPreprocessor


class InvertedIndex:
    """Builds/loads an inverted index mapping terms to {doc_id: term_frequency}."""

    def __init__(self, preprocessor: TextPreprocessor, index_file: str) -> None:
        self.preprocessor = preprocessor
        self.index_file = index_file
        self.index: dict[str, dict[int, int]] = {}
        self.doc_freq: dict[str, int] = {}
        self.filenames: list[int] = []
        self.dictionary: set[str] = set()

    def build_or_load(self, corpus_dir: str) -> None:
        """Build index from corpus if file missing; otherwise load from file."""
        if not os.path.exists(self.index_file):
            self._build_from_corpus(corpus_dir)
            self._save_to_file()
        else:
            self._load_from_file()

        self.dictionary = set(self.index.keys())
        self._compute_doc_freq()

    def _build_from_corpus(self, corpus_dir: str) -> None:
        for root, _dirs, files in os.walk(corpus_dir):
            for fname in files:
                if not fname.endswith('.txt'):
                    continue
                stem, _ = os.path.splitext(fname)
                try:
                    doc_id = int(stem)
                except ValueError:
                    continue

                self.filenames.append(doc_id)

                path = os.path.join(root, fname)
                with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
                    content = fh.read()

                tokens = self.preprocessor.preprocess(content)
                term_freq: dict[str, int] = {}
                for t in tokens:
                    term_freq[t] = term_freq.get(t, 0) + 1

                for term, freq in term_freq.items():
                    self.index.setdefault(term, {})[doc_id] = freq

        self.filenames = sorted(set(self.filenames))

    def _save_to_file(self) -> None:
        with open(self.index_file, 'w', encoding='utf-8') as fh:
            for i, term in enumerate(sorted(self.index.keys()), start=1):
                fh.write(f"{i} - {term} -> ")
                postings = self.index[term]
                posting_strs = [
                    f"({doc_id}: {freq})"
                    for doc_id, freq in sorted(postings.items())
                ]
                fh.write(", ".join(posting_strs))
                fh.write("\n")

    def _load_from_file(self) -> None:
        with open(self.index_file, 'r', encoding='utf-8', errors='ignore') as fh:
            for line in fh:
                line = line.strip()
                if ' -> ' not in line or ' - ' not in line:
                    continue

                left, right = line.split(' -> ', 1)
                _, term = left.split(' - ', 1)
                term = term.strip()
                if not term:
                    continue

                postings = re.findall(r'\((\d+):\s*(\d+)\)', right)
                if not postings:
                    continue

                self.index.setdefault(term, {})
                for doc_str, freq_str in postings:
                    doc_id = int(doc_str)
                    freq = int(freq_str)
                    self.index[term][doc_id] = freq
                    if doc_id not in self.filenames:
                        self.filenames.append(doc_id)

        self.filenames = sorted(set(self.filenames))

    def _compute_doc_freq(self) -> None:
        self.doc_freq = {t: len(self.index[t]) for t in self.dictionary
                         if t in self.index}
