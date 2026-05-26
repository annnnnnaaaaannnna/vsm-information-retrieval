"""Flask application for the VSM Information Retrieval system.

VSMEngine orchestrates preprocessing, indexing, vectorization, and retrieval.
The Flask app serves search, evaluation, experiment, and export routes.
"""

import logging
import os
from flask import Flask, render_template, request

from config import (
    CORPUS_DIR, DATA_DIR,
    INDEX_FILE_STEM, INDEX_FILE_NOSTEM,
    TFIDF_FILE_STEM, TFIDF_FILE_NOSTEM,
    QUERIES_FILE, QRELS_FILE,
    DEFAULT_TOP_K, DEFAULT_USE_STEMMING, DEFAULT_HOST, DEFAULT_PORT,
    EXPERIMENT_K_VALUES,
)
from preprocessing import TextPreprocessor
from indexer import InvertedIndex
from vectorizer import TFIDFVectorizer
from retriever import Retriever

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger('vsm')


class VSMEngine:
    """Orchestrator that wires together preprocessor, index, vectorizer,
    and retriever for one stemming configuration."""

    def __init__(self, use_stemming: bool = DEFAULT_USE_STEMMING) -> None:
        self.use_stemming = use_stemming
        stem_label = "stem" if use_stemming else "nostem"
        index_file = INDEX_FILE_STEM if use_stemming else INDEX_FILE_NOSTEM
        tfidf_file = TFIDF_FILE_STEM if use_stemming else TFIDF_FILE_NOSTEM

        logger.info("Initializing VSMEngine (stemming=%s)", use_stemming)
        self.preprocessor = TextPreprocessor(use_stemming=use_stemming)
        self.index = InvertedIndex(self.preprocessor, index_file)
        self.vectorizer = TFIDFVectorizer(self.index, tfidf_file)
        self.retriever = Retriever(self.preprocessor, self.vectorizer)

        logger.info("Building/loading inverted index from %s", index_file)
        self.index.build_or_load(CORPUS_DIR)
        logger.info("Index ready — %d terms, %d documents",
                     len(self.index.dictionary), len(self.index.filenames))

        logger.info("Computing/loading TF-IDF from %s", tfidf_file)
        self.vectorizer.compute_or_load()
        logger.info("TF-IDF ready — %d documents", len(self.vectorizer.tfidf))


def create_app() -> Flask:
    """Application factory: creates and configures the Flask app."""
    app = Flask(__name__)
    os.makedirs(DATA_DIR, exist_ok=True)

    # Initialize engine (with stemming by default)
    engine = VSMEngine(use_stemming=DEFAULT_USE_STEMMING)
    stemming_status = "On" if engine.use_stemming else "Off"

    # ---- Routes ----

    @app.route('/', methods=['GET', 'POST'])
    def search():
        if request.method == 'POST':
            query = request.form.get('query', '').strip()
            try:
                top_k = int(request.form.get('top_k', DEFAULT_TOP_K))
                top_k = max(1, min(top_k, 20))
            except (ValueError, TypeError):
                top_k = DEFAULT_TOP_K

            if not query:
                return render_template('search.html',
                                       default_top_k=DEFAULT_TOP_K,
                                       stemming_status=stemming_status)

            logger.info("Search query='%s' top_k=%d", query, top_k)
            try:
                results = engine.retriever.search(query, top_k)
            except Exception as e:
                logger.error("Search failed: %s", e)
                return render_template('error.html',
                                       error_title="Search Error",
                                       error_message=str(e))

            return render_template('results.html',
                                   results=results,
                                   query=query,
                                   top_k=top_k,
                                   stemming_status=stemming_status)

        return render_template('search.html',
                               default_top_k=DEFAULT_TOP_K,
                               stemming_status=stemming_status)

    @app.route('/api/search', methods=['POST'])
    def api_search():
        data = request.get_json(silent=True) or {}
        query = data.get('query', '').strip()
        top_k = data.get('top_k', DEFAULT_TOP_K)
        queries = data.get('queries', [])

        if queries:
            results = engine.retriever.search_batch(queries, top_k)
            formatted = {q: [(doc, round(score, 6)) for doc, score in r]
                         for q, r in results.items()}
            return {'results': formatted}

        if not query:
            return {'error': 'Missing query'}, 400

        results = engine.retriever.search(query, top_k)
        return {
            'query': query,
            'top_k': top_k,
            'results': [(doc, round(score, 6)) for doc, score in results],
        }

    @app.route('/evaluate', methods=['GET', 'POST'])
    def evaluate():
        try:
            from evaluation import QrelsBuilder, Evaluator
        except ImportError as e:
            logger.error("Failed to import evaluation module: %s", e)
            return render_template('error.html',
                                   error_title="Module Error",
                                   error_message="Evaluation module not available. "
                                   "Please ensure evaluation.py exists.")

        # Build queries/qrels if needed
        if not os.path.exists(QUERIES_FILE) or not os.path.exists(QRELS_FILE):
            logger.info("Building evaluation queries and qrels...")
            QrelsBuilder.build(QUERIES_FILE, QRELS_FILE)

        queries = QrelsBuilder.load_queries(QUERIES_FILE)
        qrels = QrelsBuilder.load_qrels(QRELS_FILE)
        evaluator = Evaluator(qrels)

        if request.method == 'POST':
            logger.info("Running evaluation on %d queries", len(queries))
            try:
                metrics_by_query, averages = evaluator.evaluate_all(
                    queries, engine.retriever, EXPERIMENT_K_VALUES)
            except Exception as e:
                logger.error("Evaluation failed: %s", e)
                return render_template('error.html',
                                       error_title="Evaluation Error",
                                       error_message=str(e))

            return render_template('evaluation.html',
                                   queries=queries,
                                   metrics_by_query=metrics_by_query,
                                   averages=averages,
                                   k_values=EXPERIMENT_K_VALUES)

        return render_template('evaluation.html',
                               queries=queries,
                               metrics_by_query=None,
                               averages=None,
                               k_values=EXPERIMENT_K_VALUES)

    @app.route('/experiment')
    def experiment():
        try:
            from experiment import StemmingExperiment
        except ImportError as e:
            logger.error("Failed to import experiment module: %s", e)
            return render_template('error.html',
                                   error_title="Module Error",
                                   error_message="Experiment module not available.")

        # Ensure queries/qrels exist
        try:
            from evaluation import QrelsBuilder
            if not os.path.exists(QUERIES_FILE) or not os.path.exists(QRELS_FILE):
                QrelsBuilder.build(QUERIES_FILE, QRELS_FILE)
            queries = QrelsBuilder.load_queries(QUERIES_FILE)
            qrels = QrelsBuilder.load_qrels(QRELS_FILE)
        except Exception as e:
            logger.error("Failed to load evaluation data: %s", e)
            return render_template('error.html',
                                   error_title="Data Error",
                                   error_message=str(e))

        logger.info("Running stemming experiment...")
        try:
            exp = StemmingExperiment(CORPUS_DIR)
            comparison, stemming_wins = exp.run(
                queries, qrels, EXPERIMENT_K_VALUES)
        except Exception as e:
            logger.error("Experiment failed: %s", e)
            return render_template('error.html',
                                   error_title="Experiment Error",
                                   error_message=str(e))

        return render_template('experiment.html',
                               comparison=comparison,
                               stemming_wins=stemming_wins)

    # ---- Error Handlers ----

    @app.errorhandler(404)
    def not_found(_e):
        return render_template('error.html',
                               error_title="Page Not Found",
                               error_message="The requested page does not exist."), 404

    @app.errorhandler(500)
    def internal_error(_e):
        return render_template('error.html',
                               error_title="Internal Server Error",
                               error_message="An unexpected error occurred. Please try again."), 500

    logger.info("Flask app created successfully")
    return app


if __name__ == '__main__':
    application = create_app()
    logger.info("Starting Flask server on %s:%d", DEFAULT_HOST, DEFAULT_PORT)
    application.run(debug=True, host=DEFAULT_HOST, port=DEFAULT_PORT)
