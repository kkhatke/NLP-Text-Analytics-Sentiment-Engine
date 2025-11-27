"""Data pipeline orchestrator for text analysis system."""

import logging
import os
from typing import Dict, List, Optional

import pandas as pd

from ..config.config import Config
from ..scraper.article_scraper import ArticleScraper
from ..cleaner.text_cleaner import TextCleaner
from ..analyzers.sentiment_analyzer import SentimentAnalyzer
from ..analyzers.readability_calculator import ReadabilityCalculator
from ..ml.ml_analyzer import MLAnalyzer
from ..ml.topic_modeler import TopicModeler
from ..analytics.analytics_generator import AnalyticsGenerator
from ..utils.logger import setup_logger
from ..utils.file_utils import read_text_file


class DataPipeline:
    """Orchestrates the entire text analysis pipeline."""

    def __init__(self, config: Config):
        """
        Initialize pipeline with configuration.

        Initializes all components including ArticleScraper, TextCleaner,
        SentimentAnalyzer, ReadabilityCalculator, MLAnalyzer, TopicModeler,
        and AnalyticsGenerator. Sets up logging for pipeline operations.

        Args:
            config: Configuration object with all settings
        """
        self.config = config

        # Set up logging
        self.logger = setup_logger(name=__name__, log_file=config.log_file, level=config.log_level)

        self.logger.info("Initializing Data Pipeline")

        # Initialize all components
        self.scraper = ArticleScraper(output_dir=config.articles_dir, log_file=config.log_file)

        self.cleaner = TextCleaner(stopwords_dir=config.stopwords_dir)

        self.sentiment_analyzer = SentimentAnalyzer(dictionary_dir=config.dictionary_dir)

        self.readability_calculator = ReadabilityCalculator()

        self.ml_analyzer = MLAnalyzer(n_clusters=config.n_clusters)

        self.topic_modeler = TopicModeler(
            n_topics=config.n_topics, n_keywords=config.n_keywords_per_topic
        )

        self.analytics_generator = AnalyticsGenerator(
            output_dir=config.reports_dir, log_level=config.log_level
        )

        # Store input data
        self.input_df: Optional[pd.DataFrame] = None
        self.results_df: Optional[pd.DataFrame] = None

        self.logger.info("Data Pipeline initialized successfully")

    def _scrape_articles(self, input_excel: str) -> Dict[int, bool]:
        """
        Step 1: Scrape all articles from input Excel.

        Reads the input Excel file and extracts all articles from the URLs.
        Logs progress and success/failure counts for monitoring.

        Args:
            input_excel: Path to input Excel file with URL_ID and URL columns

        Returns:
            Dictionary mapping URL_ID to success status

        Raises:
            FileNotFoundError: If input Excel file doesn't exist
            ValueError: If Excel file doesn't have required columns
        """
        self.logger.info(f"Step 1: Scraping articles from {input_excel}")

        # Read input Excel to store for later use
        self.input_df = pd.read_excel(input_excel)

        # Validate required columns
        required_columns = ["URL_ID", "URL"]
        missing_columns = [col for col in required_columns if col not in self.input_df.columns]
        if missing_columns:
            error_msg = f"Input Excel missing required columns: {missing_columns}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)

        # Scrape all articles
        results = self.scraper.scrape_from_excel(input_excel)

        # Log summary
        success_count = sum(1 for success in results.values() if success)
        failure_count = len(results) - success_count

        self.logger.info(
            f"Article scraping complete: {success_count} successful, "
            f"{failure_count} failed out of {len(results)} total"
        )

        return results

    def _analyze_articles(self) -> pd.DataFrame:
        """
        Step 2: Analyze all articles and collect metrics.

        For each article: reads the text file, cleans text, calculates
        sentiment scores, and calculates readability metrics. Collects
        all results into a DataFrame. Handles errors for individual
        articles and continues processing.

        Returns:
            DataFrame with all analysis results

        Raises:
            ValueError: If input_df is not loaded
        """
        self.logger.info("Step 2: Analyzing articles")

        if self.input_df is None:
            raise ValueError("Input data not loaded. Run _scrape_articles first.")

        # Initialize results list
        results = []

        # Process each article
        total_articles = len(self.input_df)
        success_count = 0
        error_count = 0

        for idx, row in self.input_df.iterrows():
            url_id = row["URL_ID"]
            url = row["URL"]

            try:
                # Read article text file
                article_path = os.path.join(self.config.articles_dir, f"{url_id}.txt")

                if not os.path.exists(article_path):
                    self.logger.warning(f"Article file not found for URL_ID {url_id}, skipping")
                    error_count += 1
                    continue

                article_text = read_text_file(article_path)

                if not article_text.strip():
                    self.logger.warning(f"Empty article text for URL_ID {url_id}, skipping")
                    error_count += 1
                    continue

                # Clean text
                cleaned_words = self.cleaner.clean_text(article_text)

                # Calculate sentiment scores
                sentiment_scores = self.sentiment_analyzer.analyze(cleaned_words)

                # Calculate readability metrics
                readability_metrics = self.readability_calculator.calculate_metrics(article_text)

                # Combine all metrics
                article_result = {
                    "URL_ID": url_id,
                    "URL": url,
                    "POSITIVE SCORE": sentiment_scores["positive_score"],
                    "NEGATIVE SCORE": sentiment_scores["negative_score"],
                    "POLARITY SCORE": sentiment_scores["polarity_score"],
                    "SUBJECTIVITY SCORE": sentiment_scores["subjectivity_score"],
                    "AVG SENTENCE LENGTH": readability_metrics["avg_sentence_length"],
                    "PERCENTAGE OF COMPLEX WORDS": readability_metrics["percentage_complex_words"],
                    "FOG INDEX": readability_metrics["fog_index"],
                    "AVG NUMBER OF WORDS PER SENTENCE": readability_metrics[
                        "avg_words_per_sentence"
                    ],
                    "COMPLEX WORD COUNT": readability_metrics["complex_word_count"],
                    "WORD COUNT": readability_metrics["word_count"],
                    "SYLLABLE PER WORD": readability_metrics["syllable_per_word"],
                    "PERSONAL PRONOUNS": readability_metrics["personal_pronouns"],
                    "AVG WORD LENGTH": readability_metrics["avg_word_length"],
                }

                results.append(article_result)
                success_count += 1

                # Log progress every 10 articles
                if (idx + 1) % 10 == 0:
                    self.logger.info(f"Progress: {idx + 1}/{total_articles} articles analyzed")

            except Exception as e:
                self.logger.error(f"Error analyzing article {url_id}: {str(e)}")
                error_count += 1
                continue

        # Create DataFrame from results
        results_df = pd.DataFrame(results)

        self.logger.info(
            f"Article analysis complete: {success_count} successful, "
            f"{error_count} errors out of {total_articles} total"
        )

        return results_df

    def _apply_ml_techniques(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 3: Apply ML techniques to add ML features to DataFrame.

        Applies TF-IDF vectorization to all articles, performs K-Means
        clustering and assigns labels, applies topic modeling and extracts
        topics, and adds cluster labels, sentiment classes, and keywords
        to the DataFrame.

        Args:
            df: DataFrame with basic analysis results

        Returns:
            DataFrame with added ML features
        """
        self.logger.info("Step 3: Applying ML techniques")

        if len(df) == 0:
            self.logger.warning("No articles to analyze with ML techniques")
            return df

        # Read all article texts for ML analysis
        texts = []
        valid_indices = []

        for idx, row in df.iterrows():
            url_id = row["URL_ID"]
            article_path = os.path.join(self.config.articles_dir, f"{url_id}.txt")

            try:
                if os.path.exists(article_path):
                    article_text = read_text_file(article_path)
                    if article_text.strip():
                        texts.append(article_text)
                        valid_indices.append(idx)
                    else:
                        self.logger.warning(f"Empty text for URL_ID {url_id}")
                else:
                    self.logger.warning(f"Article file not found for URL_ID {url_id}")
            except Exception as e:
                self.logger.error(f"Error reading article {url_id}: {str(e)}")

        if len(texts) < 2:
            self.logger.warning("Not enough articles for ML analysis (need at least 2)")
            # Add empty ML columns
            df["cluster_label"] = -1
            df["sentiment_class"] = "Unknown"
            df["top_keywords"] = ""
            return df

        # Adjust n_clusters if we have fewer articles than clusters
        n_clusters = min(self.config.n_clusters, len(texts))
        if n_clusters < self.config.n_clusters:
            self.logger.warning(
                f"Reducing n_clusters from {self.config.n_clusters} to {n_clusters} "
                f"due to limited number of articles"
            )
            self.ml_analyzer.n_clusters = n_clusters

        # Apply ML analysis
        polarity_scores = df.loc[valid_indices, "POLARITY SCORE"].tolist()
        ml_results = self.ml_analyzer.fit_transform(texts, polarity_scores)

        # Add cluster labels to DataFrame
        df["cluster_label"] = -1  # Default for articles without ML analysis
        df.loc[valid_indices, "cluster_label"] = ml_results["cluster_labels"]

        # Add sentiment classes
        df["sentiment_class"] = "Unknown"
        if ml_results["sentiment_classes"] is not None:
            df.loc[valid_indices, "sentiment_class"] = ml_results["sentiment_classes"]

        # Apply topic modeling
        try:
            self.logger.info("Applying topic modeling")
            self.topic_modeler.fit(texts)

            # Extract topics
            topics = self.topic_modeler.get_topics()
            self.logger.info(f"Extracted {len(topics)} topics")

            # Log topic keywords
            for topic_id, topic_words in enumerate(topics):
                keywords = [word for word, weight in topic_words[:5]]
                self.logger.info(f"Topic {topic_id}: {', '.join(keywords)}")

            # Extract keywords for each article
            keywords_list = []
            for text in texts:
                keywords = self.topic_modeler.extract_keywords(text, n=5)
                keywords_list.append(", ".join(keywords))

            df["top_keywords"] = ""
            df.loc[valid_indices, "top_keywords"] = keywords_list

        except Exception as e:
            self.logger.error(f"Error in topic modeling: {str(e)}")
            df["top_keywords"] = ""

        # Store ML results for visualization
        self.ml_results = ml_results

        self.logger.info("ML analysis complete")

        return df

    def _generate_analytics(self, df: pd.DataFrame) -> None:
        """
        Step 4: Generate analytics, visualizations, and reports.

        Generates statistical summaries, creates all visualizations
        (sentiment distribution, metric histograms, correlation matrix,
        cluster visualization, word cloud), and generates a summary
        HTML report.

        Args:
            df: DataFrame with all analysis results including ML features
        """
        self.logger.info("Step 4: Generating analytics and visualizations")

        if len(df) == 0:
            self.logger.warning("No data available for analytics generation")
            return

        # Generate statistical summaries
        stats = self.analytics_generator.generate_statistics(df)

        # Identify outliers
        df_with_outliers = self.analytics_generator.identify_outliers(
            df, threshold=self.config.outlier_threshold
        )

        # Read article texts for word cloud
        texts = []
        for idx, row in df.iterrows():
            url_id = row["URL_ID"]
            article_path = os.path.join(self.config.articles_dir, f"{url_id}.txt")

            try:
                if os.path.exists(article_path):
                    article_text = read_text_file(article_path)
                    if article_text.strip():
                        texts.append(article_text)
            except Exception as e:
                self.logger.error(f"Error reading article {url_id} for word cloud: {str(e)}")

        # Prepare data for cluster visualization
        vectors = None
        labels = None
        centroids = None

        if hasattr(self, "ml_results") and self.ml_results is not None:
            vectors = self.ml_results.get("reduced_vectors")
            labels = df["cluster_label"].values

            # Calculate centroids if we have valid cluster labels
            if vectors is not None and len(vectors) > 0:
                unique_labels = [label for label in set(labels) if label >= 0]
                if unique_labels:
                    centroids = []
                    for label in unique_labels:
                        cluster_mask = labels == label
                        if cluster_mask.any():
                            centroid = vectors[cluster_mask].mean(axis=0)
                            centroids.append(centroid)

                    if centroids:
                        import numpy as np

                        centroids = np.array(centroids)

        # Generate all visualizations
        self.analytics_generator.generate_visualizations(
            df=df,
            texts=texts if texts else None,
            vectors=vectors,
            labels=labels,
            centroids=centroids,
            stopwords=self.cleaner.stopwords,
        )

        # Create summary report
        self.analytics_generator.create_summary_report(df=df_with_outliers, stats=stats)

        self.logger.info("Analytics generation complete")

    def _export_results(self, df: pd.DataFrame, output_path: str) -> None:
        """
        Step 5: Export results to Excel file.

        Saves the DataFrame to Excel maintaining column order matching
        Output Data Structure.xlsx. Preserves URL_ID and URL columns
        from input.

        Args:
            df: DataFrame with all analysis results
            output_path: Path to output Excel file
        """
        self.logger.info(f"Step 5: Exporting results to {output_path}")

        if len(df) == 0:
            self.logger.warning("No data to export")
            return

        # Define the expected column order based on Output Data Structure.xlsx
        expected_columns = [
            "URL_ID",
            "URL",
            "POSITIVE SCORE",
            "NEGATIVE SCORE",
            "POLARITY SCORE",
            "SUBJECTIVITY SCORE",
            "AVG SENTENCE LENGTH",
            "PERCENTAGE OF COMPLEX WORDS",
            "FOG INDEX",
            "AVG NUMBER OF WORDS PER SENTENCE",
            "COMPLEX WORD COUNT",
            "WORD COUNT",
            "SYLLABLE PER WORD",
            "PERSONAL PRONOUNS",
            "AVG WORD LENGTH",
        ]

        # Select only the expected columns that exist in the DataFrame
        output_columns = [col for col in expected_columns if col in df.columns]

        # Add ML columns if they exist
        ml_columns = ["cluster_label", "sentiment_class", "top_keywords"]
        for col in ml_columns:
            if col in df.columns:
                output_columns.append(col)

        # Create output DataFrame with selected columns
        output_df = df[output_columns].copy()

        # Export to Excel
        try:
            output_df.to_excel(output_path, index=False, engine="openpyxl")
            self.logger.info(f"Results exported successfully to {output_path}")
            self.logger.info(f"Exported {len(output_df)} rows and {len(output_columns)} columns")
        except Exception as e:
            self.logger.error(f"Error exporting results to Excel: {str(e)}")
            raise

    def run(self, input_excel: str, output_excel: str) -> None:
        """
        Run the complete pipeline.

        Executes all pipeline steps in sequence:
        1. Scrape articles from URLs
        2. Analyze articles (sentiment and readability)
        3. Apply ML techniques (clustering and topic modeling)
        4. Generate analytics and visualizations
        5. Export results to Excel

        Logs progress at each step and handles errors gracefully,
        providing a summary at completion.

        Args:
            input_excel: Path to input Excel file with URL_ID and URL columns
            output_excel: Path to output Excel file for results
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting Text Analysis Pipeline")
        self.logger.info("=" * 80)

        try:
            # Step 1: Scrape articles
            self.logger.info("STEP 1/5: Scraping articles")
            self._scrape_articles(input_excel)

            # Step 2: Analyze articles
            self.logger.info("STEP 2/5: Analyzing articles")
            results_df = self._analyze_articles()

            if len(results_df) == 0:
                self.logger.error(
                    "No articles were successfully analyzed. Pipeline cannot continue."
                )
                return

            # Step 3: Apply ML techniques
            self.logger.info("STEP 3/5: Applying ML techniques")
            results_df = self._apply_ml_techniques(results_df)

            # Step 4: Generate analytics
            self.logger.info("STEP 4/5: Generating analytics and visualizations")
            self._generate_analytics(results_df)

            # Step 5: Export results
            self.logger.info("STEP 5/5: Exporting results")
            self._export_results(results_df, output_excel)

            # Store results for potential further use
            self.results_df = results_df

            # Log completion summary
            self.logger.info("=" * 80)
            self.logger.info("Pipeline Execution Complete")
            self.logger.info("=" * 80)
            self.logger.info(f"Total articles processed: {len(results_df)}")
            self.logger.info(f"Output file: {output_excel}")
            self.logger.info(f"Reports directory: {self.config.reports_dir}")
            self.logger.info("=" * 80)

        except FileNotFoundError as e:
            self.logger.error(f"File not found: {str(e)}")
            self.logger.error("Pipeline execution failed")
            raise

        except ValueError as e:
            self.logger.error(f"Validation error: {str(e)}")
            self.logger.error("Pipeline execution failed")
            raise

        except Exception as e:
            self.logger.error(f"Unexpected error during pipeline execution: {str(e)}")
            self.logger.error("Pipeline execution failed")
            raise
