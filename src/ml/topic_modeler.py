"""Topic modeling using Latent Dirichlet Allocation (LDA)."""

import logging
from typing import List, Optional, Tuple

import numpy as np
from gensim import corpora
from gensim.models import LdaModel
from sklearn.feature_extraction.text import TfidfVectorizer


class TopicModeler:
    """Performs topic modeling using LDA and keyword extraction."""

    def __init__(
        self,
        n_topics: int = 5,
        n_keywords: int = 10,
        passes: int = 10,
        iterations: int = 50,
        random_state: int = 42,
    ):
        """
        Initialize topic modeler with LDA configuration.

        Args:
            n_topics: Number of topics to extract
            n_keywords: Number of keywords per topic
            passes: Number of passes through the corpus during training
            iterations: Maximum number of iterations through the corpus
            random_state: Random state for reproducibility
        """
        self.n_topics = n_topics
        self.n_keywords = n_keywords
        self.passes = passes
        self.iterations = iterations
        self.random_state = random_state

        # Gensim components
        self.dictionary: Optional[corpora.Dictionary] = None
        self.corpus: Optional[List] = None
        self.lda_model: Optional[LdaModel] = None

        # Store processed texts
        self.texts: Optional[List[List[str]]] = None

        # TF-IDF for keyword extraction
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None

        self.logger = logging.getLogger(__name__)

    def _preprocess_texts(self, texts: List[str]) -> List[List[str]]:
        """
        Preprocess texts for LDA by tokenizing.

        Args:
            texts: List of text documents

        Returns:
            List of tokenized documents
        """
        processed = []
        for text in texts:
            # Simple tokenization: lowercase and split
            tokens = text.lower().split()
            # Filter out very short tokens
            tokens = [token for token in tokens if len(token) > 2]
            processed.append(tokens)

        return processed

    def fit(self, texts: List[str]) -> None:
        """
        Fit LDA model on texts.

        Args:
            texts: List of article texts

        Raises:
            ValueError: If texts list is empty
        """
        if not texts:
            raise ValueError("Cannot fit LDA model on empty text list")

        self.logger.info(
            f"Training LDA model on {len(texts)} documents with {self.n_topics} topics"
        )

        # Preprocess texts
        self.texts = self._preprocess_texts(texts)

        # Create dictionary and corpus
        self.dictionary = corpora.Dictionary(self.texts)

        # Filter extremes to remove very rare and very common words
        self.dictionary.filter_extremes(no_below=2, no_above=0.8, keep_n=1000)

        # Create corpus (bag of words representation)
        self.corpus = [self.dictionary.doc2bow(text) for text in self.texts]

        self.logger.info(f"Dictionary size: {len(self.dictionary)}")
        self.logger.info(f"Corpus size: {len(self.corpus)}")

        # Train LDA model
        self.lda_model = LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=self.n_topics,
            passes=self.passes,
            iterations=self.iterations,
            random_state=self.random_state,
            alpha="auto",
            per_word_topics=True,
        )

        self.logger.info("LDA model training complete")

    def get_topics(self) -> List[List[Tuple[str, float]]]:
        """
        Get topics with keywords and weights.

        Returns:
            List of topics, each containing keyword-weight tuples

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.lda_model is None:
            raise ValueError("Must fit model before getting topics")

        topics = []

        for topic_id in range(self.n_topics):
            # Get top words for this topic
            topic_words = self.lda_model.show_topic(topic_id, topn=self.n_keywords)
            topics.append(topic_words)

            # Log topic keywords
            keywords_str = ", ".join([f"{word}({weight:.3f})" for word, weight in topic_words[:5]])
            self.logger.debug(f"Topic {topic_id}: {keywords_str}")

        return topics

    def get_document_topics(self, text: str) -> List[Tuple[int, float]]:
        """
        Get topic distribution for a single document.

        Args:
            text: Document text

        Returns:
            List of (topic_id, probability) tuples sorted by probability

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.lda_model is None or self.dictionary is None:
            raise ValueError("Must fit model before getting document topics")

        # Preprocess text
        tokens = self._preprocess_texts([text])[0]

        # Convert to bag of words
        bow = self.dictionary.doc2bow(tokens)

        # Get topic distribution
        topic_dist = self.lda_model.get_document_topics(bow, minimum_probability=0.0)

        # Sort by probability (descending)
        topic_dist = sorted(topic_dist, key=lambda x: x[1], reverse=True)

        return topic_dist

    def extract_keywords(self, text: str, n: int = 10) -> List[str]:
        """
        Extract top N keywords from text using TF-IDF.

        Args:
            text: Document text
            n: Number of keywords to extract

        Returns:
            List of top N keywords
        """
        # Use TF-IDF for keyword extraction
        vectorizer = TfidfVectorizer(
            max_features=n * 2, stop_words="english", lowercase=True, strip_accents="unicode"
        )

        try:
            # Fit on single document
            tfidf_matrix = vectorizer.fit_transform([text])

            # Get feature names and scores
            feature_names = vectorizer.get_feature_names_out()
            tfidf_scores = tfidf_matrix.toarray()[0]

            # Get top N keywords
            top_indices = tfidf_scores.argsort()[-n:][::-1]
            keywords = [feature_names[i] for i in top_indices if tfidf_scores[i] > 0]

            return keywords[:n]

        except Exception as e:
            self.logger.warning(f"Failed to extract keywords: {e}")
            return []

    def get_topic_document_matrix(self) -> np.ndarray:
        """
        Generate topic-document matrix showing topic prominence in each article.

        Returns:
            Matrix of shape (n_documents, n_topics) with topic probabilities

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.lda_model is None or self.corpus is None:
            raise ValueError("Must fit model before generating topic-document matrix")

        n_docs = len(self.corpus)
        matrix = np.zeros((n_docs, self.n_topics))

        for doc_idx, bow in enumerate(self.corpus):
            topic_dist = self.lda_model.get_document_topics(bow, minimum_probability=0.0)
            for topic_id, prob in topic_dist:
                matrix[doc_idx, topic_id] = prob

        self.logger.info(f"Generated topic-document matrix with shape {matrix.shape}")

        return matrix
