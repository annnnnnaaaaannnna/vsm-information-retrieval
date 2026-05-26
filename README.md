# Vector Space Model — Information Retrieval System

TF-IDF + Cosine Similarity based document retrieval system with Flask web interface, evaluation metrics, and stemming comparison experiments.

## Architecture

```
app.py                  # Flask application factory + VSMEngine orchestrator
config.py               # Constants, paths, stopwords, topic clusters
preprocessing.py        # TextPreprocessor: tokenize → stopword removal → stemming
indexer.py              # InvertedIndex: build/load inverted index from corpus
vectorizer.py           # TFIDFVectorizer: TF-IDF weights + cosine similarity
retriever.py            # Retriever: query processing + ranked retrieval
evaluation.py           # QrelsBuilder + Evaluator: P@K, R@K, MAP, NDCG@K
experiment.py           # StemmingExperiment: stemming vs non-stemming comparison
requirements.txt        # Flask, NLTK
```

## Quick Start

```bash
# Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the app
python app.py

# Open http://127.0.0.1:5000
```

## Corpus

20 research paper abstracts across 5 topics (4 papers each), numbered 1–20:

| Papers | Topic | Key Vocabulary |
|--------|-------|---------------|
| 1–4 | Explainable AI | explainability, interpretability, black-box, XAI |
| 5–8 | Heart Failure Diagnosis | cardiac, echocardiography, ejection fraction, prognosis |
| 9–12 | Time Series Forecasting | ARIMA, seasonality, exponential smoothing, prediction |
| 13–16 | Neural Machine Translation | BLEU, encoder-decoder, attention, transformer |
| 17–20 | Feature Selection | dimensionality reduction, filter, wrapper, sparse |

## Features

### Search
- TF-IDF weighted vector space retrieval with cosine similarity ranking
- Porter stemming toggle (configurable)
- Top-K results with score bars and staggered animations

### Evaluation (at `/evaluate`)
- 15 test queries (13 single-topic + 2 cross-topic) with auto-generated relevance judgments
- Metrics: P@K, Recall@K, Average Precision, MAP, NDCG@K (K = 1, 3, 5, 10)
- Per-query breakdown table and macro-average summary

### Experiment (at `/experiment`)
- Automatic stemming vs non-stemming comparison
- Both engines built independently and evaluated on the same query set
- Side-by-side metrics table with delta highlighting

### API
- `POST /api/search` — JSON API for single or batch queries
- Export results as CSV or JSON from the results page

## Project Structure

```
Vector-Space-Model-VSM--main/
├── app.py                    # Entry point, Flask routes, VSMEngine
├── config.py                 # Configuration
├── preprocessing.py          # Text preprocessing
├── indexer.py                # Inverted index
├── vectorizer.py             # TF-IDF + cosine similarity
├── retriever.py              # Search + batch search
├── evaluation.py             # Qrels builder + IR metrics
├── experiment.py             # Stemming comparison
├── requirements.txt          # Dependencies
├── README.md
├── ResearchPapers/           # 20 paper abstracts (1.txt – 20.txt)
├── data/                     # Generated: queries.txt, qrels.txt
├── static/
│   ├── css/
│   │   ├── main.css          # Design system (variables, layout, glassmorphism)
│   │   └── components.css    # Buttons, forms, tables, animations
│   └── js/
│       ├── theme-toggle.js   # Dark/light theme persistence
│       └── export.js         # CSV/JSON download
└── templates/
    ├── base.html             # Layout skeleton with nav + theme toggle
    ├── search.html           # Search form with gradient hero
    ├── results.html          # Animated result cards + export
    ├── evaluation.html       # Metrics table with per-query breakdown
    ├── experiment.html       # Stemming comparison table
    └── error.html            # Friendly error page
```

## Configuration

Edit `config.py` to customize:
- `DEFAULT_TOP_K` — default number of search results (default 5)
- `DEFAULT_USE_STEMMING` — enable/disable Porter stemming (default True)
- `STOP_WORDS` — stop word set
- `TOPIC_CLUSTERS` — topic definitions for evaluation query generation

## Evaluation Results (Sample)

Macro-average across 15 queries with stemming enabled:

| Metric | Value |
|--------|-------|
| MAP | ~0.75 |
| P@5 | ~0.66 |
| P@3 | ~0.80 |
| NDCG@5 | ~0.77 |
| Recall@10 | ~0.83 |

*Actual values depend on corpus content and may vary slightly across runs.*
