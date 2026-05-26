"""Text preprocessing: tokenization, stopword removal, stemming."""

import re
import string
from nltk.stem import PorterStemmer
from nltk.tokenize import WordPunctTokenizer

from config import STOP_WORDS


class TextPreprocessor:
    """Handles text preprocessing pipeline for the VSM retrieval system.

    Pipeline: remove punctuation -> tokenize -> lowercase ->
              remove stopwords -> optionally stem.
    """

    def __init__(self, stop_words: frozenset = STOP_WORDS,
                 use_stemming: bool = True) -> None:
        self.stop_words = stop_words
        self.use_stemming = use_stemming
        self._tokenizer = WordPunctTokenizer()
        self._stemmer = PorterStemmer()

    def preprocess(self, text: str) -> list[str]:
        """Run the full preprocessing pipeline on input text.

        Args:
            text: Raw input text.

        Returns:
            List of preprocessed tokens.
        """
        processed = self._remove_punctuation(text)
        tokens = self._tokenize(processed)
        tokens = self._lowercase(tokens)
        tokens = self._remove_stopwords(tokens)
        if self.use_stemming:
            tokens = self._stem(tokens)
        return tokens

    def set_stemming(self, enabled: bool) -> None:
        """Toggle stemming on/off for experiment mode."""
        self.use_stemming = enabled

    # ---- private helpers ----

    def _remove_punctuation(self, text: str) -> str:
        no_punct = ''.join(c for c in text if c not in string.punctuation)
        allowed = set(string.ascii_letters + string.digits + ' ')
        return ''.join(c if c in allowed else ' ' for c in no_punct)

    def _tokenize(self, text: str) -> list[str]:
        tokens = self._tokenizer.tokenize(text)
        tokens = [self._remove_numbers(t) for t in tokens]
        tokens = [self._remove_single_letters(t) for t in tokens]
        tokens = [t for t in tokens if t and t.isalnum()]
        return tokens

    @staticmethod
    def _remove_numbers(token: str) -> str:
        return re.sub(r'\d', '', token)

    @staticmethod
    def _remove_single_letters(token: str) -> str:
        return re.sub(r'\b[a-zA-Z]\b', '', token)

    @staticmethod
    def _lowercase(tokens: list[str]) -> list[str]:
        return [t.lower() for t in tokens]

    def _remove_stopwords(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t not in self.stop_words]

    def _stem(self, tokens: list[str]) -> list[str]:
        return [self._stemmer.stem(t) for t in tokens]
