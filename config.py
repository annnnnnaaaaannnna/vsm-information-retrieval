"""Configuration constants for the VSM Information Retrieval system."""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(BASE_DIR, "ResearchPapers")
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

INDEX_FILE_STEM = os.path.join(BASE_DIR, "inverted_index_stem.txt")
INDEX_FILE_NOSTEM = os.path.join(BASE_DIR, "inverted_index_nostem.txt")
TFIDF_FILE_STEM = os.path.join(BASE_DIR, "TF_IDF_stem.txt")
TFIDF_FILE_NOSTEM = os.path.join(BASE_DIR, "TF_IDF_nostem.txt")

QUERIES_FILE = os.path.join(DATA_DIR, "queries.txt")
QRELS_FILE = os.path.join(DATA_DIR, "qrels.txt")
EXPERIMENT_RESULTS_FILE = os.path.join(DATA_DIR, "experiment_results.txt")

# --- Defaults ---
DEFAULT_TOP_K = 5
DEFAULT_USE_STEMMING = True
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000

# --- Stop Words ---
STOP_WORDS = frozenset([
    'a', 'is', 'the', 'of', 'all', 'and', 'to', 'can', 'be', 'as',
    'once', 'for', 'at', 'am', 'are', 'has', 'have', 'had', 'up',
    'his', 'her', 'in', 'on', 'no', 'we', 'do', 'it', 'that', 'not',
    'with', 'by', 'an', 'or', 'but', 'this', 'from', 'they', 'were',
    'been', 'which', 'their', 'would', 'about', 'there', 'each',
    'more', 'some', 'will', 'when', 'if', 'its', 'also', 'what',
    'than', 'then', 'may', 'such', 'these', 'two', 'so', 'only',
    'most', 'into', 'other', 'new', 'very', 'after', 'between',
    'should', 'could', 'our', 'my', 'me', 'he', 'she', 'them',
    'any', 'out', 'just', 'over', 'because', 'how', 'where', 'who',
    'which', 'while', 'both', 'through', 'during', 'before'
])

# --- Experiment Settings ---
EXPERIMENT_K_VALUES = [1, 3, 5, 10]

# --- Topic clusters for automatic qrels generation ---
TOPIC_CLUSTERS = {
    "Explainable AI": {
        "docs": [1, 2, 3, 4],
        "queries": [
            "explainable artificial intelligence survey",
            "interpretable machine learning methods",
            "XAI taxonomy and concepts",
        ],
    },
    "Heart Failure Diagnosis": {
        "docs": [5, 6, 7, 8],
        "queries": [
            "heart failure early diagnosis",
            "heart failure risk prediction models",
            "chronic heart failure prognosis biomarkers",
        ],
    },
    "Time Series Forecasting": {
        "docs": [9, 10, 11, 12],
        "queries": [
            "time series forecasting methods survey",
            "ARIMA exponential smoothing comparison",
            "deep learning time series prediction",
        ],
    },
    "Neural Machine Translation": {
        "docs": [13, 14, 15, 16],
        "queries": [
            "neural machine translation transformer",
            "BLEU score machine translation evaluation",
        ],
    },
    "Feature Selection": {
        "docs": [17, 18, 19, 20],
        "queries": [
            "feature selection high dimensional data",
            "filter and wrapper feature selection methods",
        ],
    },
}

# Cross-topic queries
CROSS_TOPIC_QUERIES = [
    {"query": "deep learning applications survey", "docs": [3, 11, 15]},
    {"query": "machine learning in healthcare", "docs": [2, 6]},
]
