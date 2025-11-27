"""Machine learning analyzer for text clustering and classification."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


class MLAnalyzer:
    """Applies machine learning techniques for text analysis."""

    def __init__(
        self,
        n_clusters: int = 5,
        max_features: int = 1000,
        min_df: int = 2,
        max_df: float = 0.8,
        random_state: int = 42,
    ):
        """
        Initialize ML analyzer with configuration.

        Args:
            n_clusters: Number of clusters for K-Means clustering
            max_features: Maximum number of features for TF-IDF
            min_df: Minimum document frequency for TF-IDF
            max_df: Maximum document frequency for TF-IDF
            random_state: Random state for reproducibility
        """
        self.n_clusters = n_clusters
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.random_state = random_state

        # Initialize components
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.kmeans: Optional[KMeans] = None
        self.pca: Optional[PCA] = None
        self.tsne: Optional[TSNE] = None

        # Store fitted data
        self.vectors: Optional[np.ndarray] = None
        self.cluster_labels: Optional[np.ndarray] = None
        self.reduced_vectors: Optional[np.ndarray] = None

        self.logger = logging.getLogger(__name__)

    def vectorize_tfidf(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to TF-IDF vectors.

        Args:
            texts: List of text documents

        Returns:
            TF-IDF matrix as numpy array

        Raises:
            ValueError: If texts list is empty
        """
        if not texts:
            raise ValueError("Cannot vectorize empty text list")

        self.logger.info(f"Vectorizing {len(texts)} texts with TF-IDF")

        # Initialize vectorizer with parameters
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
        )

        # Fit and transform texts
        self.vectors = self.vectorizer.fit_transform(texts).toarray()

        self.logger.info(f"Created TF-IDF matrix with shape {self.vectors.shape}")

        return self.vectors

    def cluster_kmeans(self, vectors: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Apply K-Means clustering to vectors.

        Args:
            vectors: TF-IDF vectors (uses stored vectors if None)

        Returns:
            Cluster labels for each document

        Raises:
            ValueError: If vectors is None and no vectors are stored
        """
        if vectors is None:
            if self.vectors is None:
                raise ValueError("No vectors available for clustering")
            vectors = self.vectors

        self.logger.info(f"Applying K-Means clustering with {self.n_clusters} clusters")

        # Initialize and fit K-Means
        self.kmeans = KMeans(
            n_clusters=self.n_clusters, random_state=self.random_state, n_init=10, max_iter=300
        )

        self.cluster_labels = self.kmeans.fit_predict(vectors)

        # Calculate silhouette score for cluster quality
        if len(np.unique(self.cluster_labels)) > 1:
            silhouette = silhouette_score(vectors, self.cluster_labels)
            self.logger.info(f"Silhouette score: {silhouette:.4f}")

        self.logger.info(
            f"Clustering complete. Cluster distribution: {np.bincount(self.cluster_labels)}"
        )

        return self.cluster_labels

    def find_optimal_clusters(
        self, vectors: Optional[np.ndarray] = None, max_k: int = 10, min_k: int = 2
    ) -> int:
        """
        Find optimal number of clusters using Elbow Method.

        Args:
            vectors: TF-IDF vectors (uses stored vectors if None)
            max_k: Maximum number of clusters to try
            min_k: Minimum number of clusters to try

        Returns:
            Optimal number of clusters

        Raises:
            ValueError: If vectors is None and no vectors are stored
        """
        if vectors is None:
            if self.vectors is None:
                raise ValueError("No vectors available for finding optimal clusters")
            vectors = self.vectors

        self.logger.info(f"Finding optimal clusters using Elbow Method (k={min_k} to {max_k})")

        inertias = []
        silhouette_scores = []
        k_range = range(min_k, min(max_k + 1, len(vectors)))

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(vectors)
            inertias.append(kmeans.inertia_)

            # Calculate silhouette score
            if k > 1:
                score = silhouette_score(vectors, labels)
                silhouette_scores.append(score)
            else:
                silhouette_scores.append(0)

        # Find elbow point using rate of change
        if len(inertias) > 2:
            # Calculate second derivative to find elbow
            diffs = np.diff(inertias)
            diff_diffs = np.diff(diffs)
            elbow_idx = np.argmax(diff_diffs) + min_k
        else:
            elbow_idx = min_k

        # Also consider best silhouette score
        if silhouette_scores:
            best_silhouette_idx = np.argmax(silhouette_scores) + min_k
            self.logger.info(
                f"Elbow method suggests k={elbow_idx}, "
                f"best silhouette score at k={best_silhouette_idx}"
            )

            # Use silhouette score as tiebreaker
            optimal_k = best_silhouette_idx
        else:
            optimal_k = elbow_idx

        self.logger.info(f"Optimal number of clusters: {optimal_k}")

        return optimal_k

    def extract_cluster_keywords(self, cluster_id: int, n_keywords: int = 10) -> List[str]:
        """
        Extract top keywords for a specific cluster using TF-IDF scores.

        Args:
            cluster_id: ID of the cluster
            n_keywords: Number of top keywords to extract

        Returns:
            List of top keywords for the cluster

        Raises:
            ValueError: If clustering hasn't been performed or cluster_id is invalid
        """
        if self.vectorizer is None or self.vectors is None or self.cluster_labels is None:
            raise ValueError("Must perform vectorization and clustering first")

        if cluster_id < 0 or cluster_id >= self.n_clusters:
            raise ValueError(f"Invalid cluster_id: {cluster_id}")

        # Get documents in this cluster
        cluster_mask = self.cluster_labels == cluster_id
        cluster_vectors = self.vectors[cluster_mask]

        if len(cluster_vectors) == 0:
            self.logger.warning(f"Cluster {cluster_id} is empty")
            return []

        # Calculate mean TF-IDF scores for this cluster
        mean_tfidf = cluster_vectors.mean(axis=0)

        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()

        # Get top keywords
        top_indices = mean_tfidf.argsort()[-n_keywords:][::-1]
        keywords = [feature_names[i] for i in top_indices]

        self.logger.debug(f"Cluster {cluster_id} keywords: {keywords}")

        return keywords

    def classify_sentiment(self, polarity_score: float) -> str:
        """
        Classify sentiment based on polarity score thresholds.

        Args:
            polarity_score: Polarity score from sentiment analysis

        Returns:
            Sentiment class: 'Positive', 'Negative', or 'Neutral'
        """
        if polarity_score > 0.1:
            return "Positive"
        elif polarity_score < -0.1:
            return "Negative"
        else:
            return "Neutral"

    def reduce_dimensions(
        self, vectors: Optional[np.ndarray] = None, method: str = "pca", n_components: int = 2
    ) -> np.ndarray:
        """
        Apply dimensionality reduction for visualization.

        Args:
            vectors: TF-IDF vectors (uses stored vectors if None)
            method: Reduction method ('pca' or 'tsne')
            n_components: Number of dimensions to reduce to

        Returns:
            Reduced vectors

        Raises:
            ValueError: If vectors is None and no vectors are stored, or invalid method
        """
        if vectors is None:
            if self.vectors is None:
                raise ValueError("No vectors available for dimensionality reduction")
            vectors = self.vectors

        method = method.lower()

        if method == "pca":
            self.logger.info(f"Applying PCA to reduce to {n_components} dimensions")
            self.pca = PCA(n_components=n_components, random_state=self.random_state)
            self.reduced_vectors = self.pca.fit_transform(vectors)

            # Log explained variance
            explained_var = self.pca.explained_variance_ratio_.sum()
            self.logger.info(f"PCA explained variance: {explained_var:.4f}")

        elif method == "tsne":
            self.logger.info(f"Applying t-SNE to reduce to {n_components} dimensions")

            # Use PCA first if dimensions are too high (t-SNE recommendation)
            if vectors.shape[1] > 50:
                self.logger.info("Pre-reducing with PCA before t-SNE")
                pca_temp = PCA(n_components=50, random_state=self.random_state)
                vectors = pca_temp.fit_transform(vectors)

            self.tsne = TSNE(
                n_components=n_components,
                random_state=self.random_state,
                perplexity=min(30, len(vectors) - 1),
                n_iter=1000,
            )
            self.reduced_vectors = self.tsne.fit_transform(vectors)

        else:
            raise ValueError(f"Invalid method: {method}. Must be 'pca' or 'tsne'")

        self.logger.info(f"Dimensionality reduction complete. Shape: {self.reduced_vectors.shape}")

        return self.reduced_vectors

    def fit_transform(
        self, texts: List[str], polarity_scores: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Apply all ML techniques to texts.

        Args:
            texts: List of article texts
            polarity_scores: Optional list of polarity scores for sentiment classification

        Returns:
            Dictionary with all ML results including:
                - vectors: TF-IDF vectors
                - cluster_labels: Cluster assignments
                - reduced_vectors: 2D reduced vectors for visualization
                - cluster_keywords: Keywords for each cluster
                - sentiment_classes: Sentiment classifications (if polarity_scores provided)

        Raises:
            ValueError: If texts list is empty
        """
        if not texts:
            raise ValueError("Cannot fit_transform with empty text list")

        self.logger.info(f"Starting ML analysis on {len(texts)} texts")

        # Step 1: Vectorize texts
        vectors = self.vectorize_tfidf(texts)

        # Step 2: Apply clustering
        cluster_labels = self.cluster_kmeans(vectors)

        # Step 3: Extract keywords for each cluster
        cluster_keywords = {}
        for cluster_id in range(self.n_clusters):
            keywords = self.extract_cluster_keywords(cluster_id)
            cluster_keywords[cluster_id] = keywords

        # Step 4: Perform dimensionality reduction
        reduced_vectors = self.reduce_dimensions(vectors, method="pca")

        # Step 5: Classify sentiment if polarity scores provided
        sentiment_classes = None
        if polarity_scores is not None:
            sentiment_classes = [self.classify_sentiment(score) for score in polarity_scores]

            # Log sentiment distribution
            unique, counts = np.unique(sentiment_classes, return_counts=True)
            sentiment_dist = dict(zip(unique, counts))
            self.logger.info(f"Sentiment distribution: {sentiment_dist}")

        results = {
            "vectors": vectors,
            "cluster_labels": cluster_labels.tolist(),
            "reduced_vectors": reduced_vectors,
            "cluster_keywords": cluster_keywords,
            "sentiment_classes": sentiment_classes,
        }

        self.logger.info("ML analysis complete")

        return results
