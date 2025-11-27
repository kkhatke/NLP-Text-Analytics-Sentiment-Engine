"""Analytics and visualization generation for text analysis results."""

import logging
import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as scipy_stats
from wordcloud import WordCloud

from ..utils.logger import setup_logger
from ..utils.file_utils import ensure_directory


class AnalyticsGenerator:
    """Generates analytics, statistics, and visualizations for text analysis results."""

    def __init__(self, output_dir: str = "reports", log_level: str = "INFO"):
        """
        Initialize analytics generator.

        Args:
            output_dir: Directory to save reports and visualizations
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.output_dir = output_dir
        self.logger = setup_logger(__name__, "text_analysis.log", log_level)

        # Create output directory
        ensure_directory(self.output_dir)
        self.logger.info(f"Analytics output directory: {self.output_dir}")

        # Set up matplotlib and seaborn styling
        self._setup_plotting_style()

    def _setup_plotting_style(self) -> None:
        """Configure matplotlib and seaborn styling for consistent visualizations."""
        # Set seaborn style
        sns.set_style("whitegrid")
        sns.set_palette("husl")

        # Configure matplotlib defaults
        plt.rcParams["figure.figsize"] = (12, 8)
        plt.rcParams["font.size"] = 10
        plt.rcParams["axes.titlesize"] = 14
        plt.rcParams["axes.labelsize"] = 12
        plt.rcParams["xtick.labelsize"] = 10
        plt.rcParams["ytick.labelsize"] = 10
        plt.rcParams["legend.fontsize"] = 10

        self.logger.debug("Plotting style configured")

    def generate_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate statistical summaries for all numeric metrics.

        Computes descriptive statistics (mean, median, std, quartiles) and
        correlation analysis for all numeric columns in the DataFrame.

        Args:
            df: DataFrame with all metrics

        Returns:
            Dictionary with statistical summaries including:
                - descriptive_stats: DataFrame with mean, median, std, quartiles
                - correlations: Correlation matrix for numeric columns
                - top_correlations: List of strongest correlations
        """
        self.logger.info("Generating statistical summaries")

        # Select only numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Remove ID columns from analysis
        numeric_cols = [col for col in numeric_cols if "id" not in col.lower()]

        if not numeric_cols:
            self.logger.warning("No numeric columns found for statistical analysis")
            return {}

        # Compute descriptive statistics
        descriptive_stats = df[numeric_cols].describe()

        # Add additional statistics
        descriptive_stats.loc["median"] = df[numeric_cols].median()
        descriptive_stats.loc["variance"] = df[numeric_cols].var()

        # Compute correlation matrix
        correlation_matrix = df[numeric_cols].corr()

        # Find top correlations (excluding diagonal)
        top_correlations = self._find_top_correlations(correlation_matrix, n=10)

        stats_summary = {
            "descriptive_stats": descriptive_stats,
            "correlations": correlation_matrix,
            "top_correlations": top_correlations,
            "numeric_columns": numeric_cols,
        }

        self.logger.info(f"Statistical analysis complete for {len(numeric_cols)} metrics")
        return stats_summary

    def _find_top_correlations(self, corr_matrix: pd.DataFrame, n: int = 10) -> List[tuple]:
        """
        Find the top N strongest correlations in a correlation matrix.

        Args:
            corr_matrix: Correlation matrix
            n: Number of top correlations to return

        Returns:
            List of tuples (var1, var2, correlation_value)
        """
        # Get upper triangle of correlation matrix (excluding diagonal)
        upper_triangle = np.triu(corr_matrix, k=1)

        # Find indices of non-zero correlations
        correlations = []
        for i in range(len(corr_matrix)):
            for j in range(i + 1, len(corr_matrix)):
                if not np.isnan(upper_triangle[i, j]):
                    correlations.append(
                        (corr_matrix.index[i], corr_matrix.columns[j], upper_triangle[i, j])
                    )

        # Sort by absolute correlation value
        correlations.sort(key=lambda x: abs(x[2]), reverse=True)

        return correlations[:n]

    def identify_outliers(self, df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
        """
        Identify outliers using Z-score method.

        Calculates Z-scores for all numeric columns and flags articles
        where any metric has a Z-score exceeding the threshold.

        Args:
            df: DataFrame with all metrics
            threshold: Z-score threshold for outlier detection (default: 3.0)

        Returns:
            DataFrame with original data plus outlier flags and Z-scores
        """
        self.logger.info(f"Identifying outliers with Z-score threshold: {threshold}")

        # Create a copy to avoid modifying original
        result_df = df.copy()

        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if "id" not in col.lower()]

        if not numeric_cols:
            self.logger.warning("No numeric columns found for outlier detection")
            return result_df

        # Calculate Z-scores for each numeric column
        z_scores = pd.DataFrame()
        for col in numeric_cols:
            # Calculate Z-score
            mean = df[col].mean()
            std = df[col].std()

            if std > 0:
                z_scores[f"{col}_zscore"] = (df[col] - mean) / std
            else:
                z_scores[f"{col}_zscore"] = 0

        # Identify outliers (any Z-score > threshold)
        outlier_mask = (z_scores.abs() > threshold).any(axis=1)
        result_df["is_outlier"] = outlier_mask

        # Add Z-scores to result
        for col in z_scores.columns:
            result_df[col] = z_scores[col]

        outlier_count = outlier_mask.sum()
        self.logger.info(f"Identified {outlier_count} outliers out of {len(df)} articles")

        return result_df

    def plot_sentiment_distribution(
        self, df: pd.DataFrame, sentiment_col: str = "sentiment_class"
    ) -> None:
        """
        Create sentiment distribution pie chart.

        Shows the proportion of Positive, Negative, and Neutral articles
        as a pie chart and saves it as a PNG file.

        Args:
            df: DataFrame with sentiment classifications
            sentiment_col: Name of the column containing sentiment classes
        """
        self.logger.info("Generating sentiment distribution visualization")

        try:
            # Check if sentiment column exists
            if sentiment_col not in df.columns:
                self.logger.warning(f"Column '{sentiment_col}' not found in DataFrame")
                return

            # Count sentiment classes
            sentiment_counts = df[sentiment_col].value_counts()

            # Create pie chart
            fig, ax = plt.subplots(figsize=(10, 8))
            colors = ["#2ecc71", "#e74c3c", "#95a5a6"]  # Green, Red, Gray
            explode = [0.05] * len(sentiment_counts)  # Slightly separate slices

            ax.pie(
                sentiment_counts.values,
                labels=sentiment_counts.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=colors[: len(sentiment_counts)],
                explode=explode,
            )

            ax.set_title("Sentiment Distribution Across Articles", fontsize=16, fontweight="bold")

            # Save figure
            output_path = os.path.join(self.output_dir, "sentiment_distribution.png")
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            self.logger.info(f"Sentiment distribution saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error creating sentiment distribution plot: {str(e)}")

    def plot_metric_histograms(self, df: pd.DataFrame) -> None:
        """
        Create histograms for key metrics.

        Generates histogram plots for important metrics like sentiment scores,
        readability metrics, and saves them as PNG files.

        Args:
            df: DataFrame with all metrics
        """
        self.logger.info("Generating metric histograms")

        try:
            # Define key metrics to visualize
            key_metrics = [
                "POSITIVE SCORE",
                "NEGATIVE SCORE",
                "POLARITY SCORE",
                "SUBJECTIVITY SCORE",
                "FOG INDEX",
                "AVG SENTENCE LENGTH",
                "PERCENTAGE OF COMPLEX WORDS",
                "AVG WORD LENGTH",
            ]

            # Filter to metrics that exist in DataFrame
            available_metrics = [m for m in key_metrics if m in df.columns]

            if not available_metrics:
                self.logger.warning("No key metrics found for histogram visualization")
                return

            # Create subplots
            n_metrics = len(available_metrics)
            n_cols = 3
            n_rows = (n_metrics + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            axes = axes.flatten() if n_metrics > 1 else [axes]

            for idx, metric in enumerate(available_metrics):
                ax = axes[idx]

                # Create histogram
                ax.hist(df[metric].dropna(), bins=30, edgecolor="black", alpha=0.7)
                ax.set_xlabel(metric)
                ax.set_ylabel("Frequency")
                ax.set_title(f"Distribution of {metric}")
                ax.grid(True, alpha=0.3)

            # Hide unused subplots
            for idx in range(n_metrics, len(axes)):
                axes[idx].set_visible(False)

            plt.suptitle("Metric Distributions", fontsize=16, fontweight="bold", y=1.00)
            plt.tight_layout()

            # Save figure
            output_path = os.path.join(self.output_dir, "metric_histograms.png")
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            self.logger.info(f"Metric histograms saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error creating metric histograms: {str(e)}")

    def plot_correlation_matrix(self, df: pd.DataFrame) -> None:
        """
        Create correlation matrix heatmap.

        Generates a heatmap showing correlations between all numeric metrics
        and saves it as a PNG file.

        Args:
            df: DataFrame with all metrics
        """
        self.logger.info("Generating correlation matrix heatmap")

        try:
            # Select numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [
                col
                for col in numeric_cols
                if "id" not in col.lower() and "zscore" not in col.lower()
            ]

            if len(numeric_cols) < 2:
                self.logger.warning("Not enough numeric columns for correlation matrix")
                return

            # Compute correlation matrix
            corr_matrix = df[numeric_cols].corr()

            # Create heatmap
            fig, ax = plt.subplots(figsize=(14, 12))

            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                ax=ax,
            )

            ax.set_title("Correlation Matrix of Metrics", fontsize=16, fontweight="bold")
            plt.tight_layout()

            # Save figure
            output_path = os.path.join(self.output_dir, "correlation_matrix.png")
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            self.logger.info(f"Correlation matrix saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error creating correlation matrix: {str(e)}")

    def plot_metric_boxplots(self, df: pd.DataFrame) -> None:
        """
        Create box plots for metric distributions.

        Generates box plots to show the distribution and outliers for
        key metrics and saves them as PNG files.

        Args:
            df: DataFrame with all metrics
        """
        self.logger.info("Generating metric box plots")

        try:
            # Define key metrics for box plots
            key_metrics = [
                "POSITIVE SCORE",
                "NEGATIVE SCORE",
                "POLARITY SCORE",
                "SUBJECTIVITY SCORE",
                "FOG INDEX",
                "AVG SENTENCE LENGTH",
            ]

            # Filter to available metrics
            available_metrics = [m for m in key_metrics if m in df.columns]

            if not available_metrics:
                self.logger.warning("No key metrics found for box plot visualization")
                return

            # Create subplots
            n_metrics = len(available_metrics)
            n_cols = 3
            n_rows = (n_metrics + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            axes = axes.flatten() if n_metrics > 1 else [axes]

            for idx, metric in enumerate(available_metrics):
                ax = axes[idx]

                # Create box plot
                ax.boxplot(df[metric].dropna(), vert=True)
                ax.set_ylabel(metric)
                ax.set_title(f"Box Plot: {metric}")
                ax.grid(True, alpha=0.3)

            # Hide unused subplots
            for idx in range(n_metrics, len(axes)):
                axes[idx].set_visible(False)

            plt.suptitle("Metric Box Plots", fontsize=16, fontweight="bold", y=1.00)
            plt.tight_layout()

            # Save figure
            output_path = os.path.join(self.output_dir, "metric_boxplots.png")
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            self.logger.info(f"Metric box plots saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error creating metric box plots: {str(e)}")

    def plot_cluster_visualization(
        self, vectors: np.ndarray, labels: np.ndarray, centroids: Optional[np.ndarray] = None
    ) -> None:
        """
        Create 2D cluster visualization.

        Visualizes article clusters in 2D space using reduced dimensions.
        Colors points by cluster label and optionally adds cluster centroids.

        Args:
            vectors: 2D array of reduced vectors (n_samples, 2)
            labels: Cluster labels for each article
            centroids: Optional cluster centroids in 2D space
        """
        self.logger.info("Generating cluster visualization")

        try:
            if vectors.shape[1] != 2:
                self.logger.error(f"Expected 2D vectors, got shape {vectors.shape}")
                return

            # Create scatter plot
            fig, ax = plt.subplots(figsize=(12, 10))

            # Get unique labels
            unique_labels = np.unique(labels)
            colors = plt.cm.get_cmap("tab10", len(unique_labels))

            # Plot each cluster
            for idx, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(
                    vectors[mask, 0],
                    vectors[mask, 1],
                    c=[colors(idx)],
                    label=f"Cluster {label}",
                    alpha=0.6,
                    s=100,
                    edgecolors="black",
                    linewidth=0.5,
                )

            # Plot centroids if provided
            if centroids is not None and centroids.shape[1] == 2:
                ax.scatter(
                    centroids[:, 0],
                    centroids[:, 1],
                    c="red",
                    marker="X",
                    s=300,
                    edgecolors="black",
                    linewidth=2,
                    label="Centroids",
                    zorder=5,
                )

            ax.set_xlabel("Dimension 1", fontsize=12)
            ax.set_ylabel("Dimension 2", fontsize=12)
            ax.set_title("Article Clustering Visualization (2D)", fontsize=16, fontweight="bold")
            ax.legend(loc="best")
            ax.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save figure
            output_path = os.path.join(self.output_dir, "cluster_visualization.png")
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            self.logger.info(f"Cluster visualization saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error creating cluster visualization: {str(e)}")

    def generate_word_cloud(self, texts: List[str], stopwords: Optional[set] = None) -> None:
        """
        Generate word cloud visualization from all article texts.

        Creates a word cloud showing the most frequent terms across all
        articles and saves it as a PNG file.

        Args:
            texts: List of article texts
            stopwords: Optional set of stopwords to exclude
        """
        self.logger.info("Generating word cloud")

        try:
            # Combine all texts
            combined_text = " ".join(texts)

            if not combined_text.strip():
                self.logger.warning("No text available for word cloud generation")
                return

            # Configure word cloud parameters
            wordcloud = WordCloud(
                width=1600,
                height=800,
                background_color="white",
                colormap="viridis",
                max_words=200,
                stopwords=stopwords,
                relative_scaling=0.5,
                min_font_size=10,
            ).generate(combined_text)

            # Create figure
            fig, ax = plt.subplots(figsize=(16, 8))
            ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")
            ax.set_title("Word Cloud: Most Frequent Terms", fontsize=18, fontweight="bold", pad=20)

            plt.tight_layout()

            # Save figure
            output_path = os.path.join(self.output_dir, "word_cloud.png")
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            self.logger.info(f"Word cloud saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error generating word cloud: {str(e)}")

    def create_summary_report(
        self, df: pd.DataFrame, stats: Dict[str, Any], output_path: Optional[str] = None
    ) -> None:
        """
        Create HTML summary report with findings and visualizations.

        Generates a comprehensive HTML report including key statistics,
        findings, and embedded visualizations for sentiment analysis,
        readability, clustering, and topics.

        Args:
            df: DataFrame with all metrics
            stats: Dictionary with statistical summaries
            output_path: Optional custom path for the report (default: reports/summary_report.html)
        """
        self.logger.info("Creating summary report")

        try:
            if output_path is None:
                output_path = os.path.join(self.output_dir, "summary_report.html")

            # Build HTML content
            html_content = self._build_html_report(df, stats)

            # Write to file
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            self.logger.info(f"Summary report saved to {output_path}")

        except Exception as e:
            self.logger.error(f"Error creating summary report: {str(e)}")

    def _build_html_report(self, df: pd.DataFrame, stats: Dict[str, Any]) -> str:
        """
        Build HTML content for the summary report.

        Args:
            df: DataFrame with all metrics
            stats: Dictionary with statistical summaries

        Returns:
            HTML content as string
        """
        # Extract key statistics
        n_articles = len(df)

        # Get descriptive stats if available
        desc_stats = stats.get("descriptive_stats", pd.DataFrame())
        top_corr = stats.get("top_correlations", [])

        # Build HTML
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Text Analysis Summary Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-bottom: 2px solid #95a5a6;
            padding-bottom: 5px;
        }}
        h3 {{
            color: #7f8c8d;
        }}
        .section {{
            background-color: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .stat-box {{
            display: inline-block;
            background-color: #ecf0f1;
            padding: 15px;
            margin: 10px;
            border-radius: 5px;
            min-width: 200px;
        }}
        .stat-label {{
            font-weight: bold;
            color: #7f8c8d;
            font-size: 0.9em;
        }}
        .stat-value {{
            font-size: 1.5em;
            color: #2c3e50;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        img {{
            max-width: 100%;
            height: auto;
            margin: 20px 0;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        .correlation-item {{
            padding: 8px;
            margin: 5px 0;
            background-color: #ecf0f1;
            border-radius: 3px;
        }}
    </style>
</head>
<body>
    <h1>Text Analysis Summary Report</h1>

    <div class="section">
        <h2>Overview</h2>
        <div class="stat-box">
            <div class="stat-label">Total Articles Analyzed</div>
            <div class="stat-value">{n_articles}</div>
        </div>
"""

        # Add sentiment distribution if available
        if "sentiment_class" in df.columns:
            sentiment_counts = df["sentiment_class"].value_counts()
            for sentiment, count in sentiment_counts.items():
                percentage = (count / n_articles) * 100
                html += f"""
        <div class="stat-box">
            <div class="stat-label">{sentiment} Articles</div>
            <div class="stat-value">{count} ({percentage:.1f}%)</div>
        </div>
"""

        html += """
    </div>

    <div class="section">
        <h2>Sentiment Analysis</h2>
        <p>Distribution of sentiment across all analyzed articles:</p>
        <img src="sentiment_distribution.png" alt="Sentiment Distribution">
    </div>
"""

        # Add key statistics
        if not desc_stats.empty:
            html += """
    <div class="section">
        <h2>Key Metrics Statistics</h2>
        <p>Descriptive statistics for important metrics:</p>
"""
            # Select key metrics for display
            key_metrics = [
                "POSITIVE SCORE",
                "NEGATIVE SCORE",
                "POLARITY SCORE",
                "SUBJECTIVITY SCORE",
                "FOG INDEX",
                "AVG SENTENCE LENGTH",
            ]
            available_metrics = [m for m in key_metrics if m in desc_stats.columns]

            if available_metrics:
                html += "<table><thead><tr><th>Metric</th><th>Mean</th><th>Median</th><th>Std Dev</th><th>Min</th><th>Max</th></tr></thead><tbody>"

                for metric in available_metrics:
                    mean_val = (
                        desc_stats.loc["mean", metric]
                        if "mean" in desc_stats.index
                        else desc_stats.loc["50%", metric]
                    )
                    median_val = (
                        desc_stats.loc["median", metric]
                        if "median" in desc_stats.index
                        else desc_stats.loc["50%", metric]
                    )
                    std_val = desc_stats.loc["std", metric]
                    min_val = desc_stats.loc["min", metric]
                    max_val = desc_stats.loc["max", metric]

                    html += f"""
                <tr>
                    <td>{metric}</td>
                    <td>{mean_val:.4f}</td>
                    <td>{median_val:.4f}</td>
                    <td>{std_val:.4f}</td>
                    <td>{min_val:.4f}</td>
                    <td>{max_val:.4f}</td>
                </tr>
"""
                html += "</tbody></table>"

            html += """
    </div>
"""

        # Add metric visualizations
        html += """
    <div class="section">
        <h2>Metric Distributions</h2>
        <p>Histograms showing the distribution of key metrics:</p>
        <img src="metric_histograms.png" alt="Metric Histograms">

        <h3>Box Plots</h3>
        <p>Box plots showing metric distributions and outliers:</p>
        <img src="metric_boxplots.png" alt="Metric Box Plots">
    </div>
"""

        # Add correlations
        if top_corr:
            html += """
    <div class="section">
        <h2>Top Correlations</h2>
        <p>Strongest correlations between metrics:</p>
"""
            for var1, var2, corr_val in top_corr[:5]:
                html += f"""
        <div class="correlation-item">
            <strong>{var1}</strong> ↔ <strong>{var2}</strong>: {corr_val:.3f}
        </div>
"""
            html += """
        <h3>Correlation Matrix</h3>
        <img src="correlation_matrix.png" alt="Correlation Matrix">
    </div>
"""

        # Add clustering section
        html += """
    <div class="section">
        <h2>Clustering Analysis</h2>
        <p>Articles grouped by similarity using machine learning clustering:</p>
        <img src="cluster_visualization.png" alt="Cluster Visualization">
    </div>
"""

        # Add word cloud
        html += """
    <div class="section">
        <h2>Word Cloud</h2>
        <p>Most frequent terms across all articles:</p>
        <img src="word_cloud.png" alt="Word Cloud">
    </div>
"""

        # Add outliers section if available
        if "is_outlier" in df.columns:
            outlier_count = df["is_outlier"].sum()
            outlier_pct = (outlier_count / n_articles) * 100
            html += f"""
    <div class="section">
        <h2>Outlier Detection</h2>
        <p>Articles with unusual metric values (Z-score > 3.0):</p>
        <div class="stat-box">
            <div class="stat-label">Outliers Detected</div>
            <div class="stat-value">{outlier_count} ({outlier_pct:.1f}%)</div>
        </div>
    </div>
"""

        html += """
</body>
</html>
"""

        return html

    def generate_visualizations(
        self,
        df: pd.DataFrame,
        texts: Optional[List[str]] = None,
        vectors: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        centroids: Optional[np.ndarray] = None,
        stopwords: Optional[set] = None,
    ) -> None:
        """
        Generate all visualizations.

        Orchestrates the creation of all visualization plots including
        sentiment distribution, metric histograms, correlation matrix,
        box plots, cluster visualization, and word cloud. Handles errors
        for individual plots gracefully.

        Args:
            df: DataFrame with all metrics
            texts: Optional list of article texts for word cloud
            vectors: Optional 2D reduced vectors for cluster visualization
            labels: Optional cluster labels for visualization
            centroids: Optional cluster centroids for visualization
            stopwords: Optional stopwords for word cloud
        """
        self.logger.info("Starting visualization generation")

        visualization_methods = [
            ("Sentiment Distribution", lambda: self.plot_sentiment_distribution(df)),
            ("Metric Histograms", lambda: self.plot_metric_histograms(df)),
            ("Correlation Matrix", lambda: self.plot_correlation_matrix(df)),
            ("Metric Box Plots", lambda: self.plot_metric_boxplots(df)),
        ]

        # Add cluster visualization if data is provided
        if vectors is not None and labels is not None:
            visualization_methods.append(
                (
                    "Cluster Visualization",
                    lambda: self.plot_cluster_visualization(vectors, labels, centroids),
                )
            )

        # Add word cloud if texts are provided
        if texts is not None:
            visualization_methods.append(
                ("Word Cloud", lambda: self.generate_word_cloud(texts, stopwords))
            )

        # Execute each visualization method
        success_count = 0
        for viz_name, viz_method in visualization_methods:
            try:
                viz_method()
                success_count += 1
            except Exception as e:
                self.logger.error(f"Failed to generate {viz_name}: {str(e)}")

        self.logger.info(
            f"Visualization generation complete: {success_count}/{len(visualization_methods)} successful"
        )
