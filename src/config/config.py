"""Configuration management for the text analysis system."""

import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """Configuration settings for the text analysis system."""

    # Input/Output paths
    input_excel: str = "Input.xlsx"
    output_excel: str = "Output_completed.xlsx"
    articles_dir: str = "files"
    reports_dir: str = "reports"

    # Data paths
    stopwords_dir: str = "data/stopwords"
    dictionary_dir: str = "data/dictionaries"

    # ML parameters
    n_clusters: int = 5
    n_topics: int = 5
    n_keywords_per_topic: int = 10

    # Analytics parameters
    outlier_threshold: float = 3.0

    # Logging
    log_level: str = "INFO"
    log_file: str = "text_analysis.log"

    @classmethod
    def from_file(cls, config_path: str) -> "Config":
        """
        Load configuration from JSON file.

        Args:
            config_path: Path to JSON configuration file

        Returns:
            Config object with loaded settings

        Raises:
            FileNotFoundError: If config file doesn't exist
            json.JSONDecodeError: If config file is not valid JSON
            ValueError: If config contains invalid parameters
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        # Create Config instance with loaded data
        config = cls(**config_data)
        config.validate()

        return config

    def validate(self) -> None:
        """
        Validate configuration parameters.

        Raises:
            ValueError: If any configuration parameter is invalid
        """
        # Validate paths are not empty
        if not self.input_excel:
            raise ValueError("input_excel cannot be empty")
        if not self.output_excel:
            raise ValueError("output_excel cannot be empty")
        if not self.articles_dir:
            raise ValueError("articles_dir cannot be empty")
        if not self.reports_dir:
            raise ValueError("reports_dir cannot be empty")
        if not self.stopwords_dir:
            raise ValueError("stopwords_dir cannot be empty")
        if not self.dictionary_dir:
            raise ValueError("dictionary_dir cannot be empty")

        # Validate ML parameters
        if self.n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {self.n_clusters}")
        if self.n_topics < 1:
            raise ValueError(f"n_topics must be >= 1, got {self.n_topics}")
        if self.n_keywords_per_topic < 1:
            raise ValueError(f"n_keywords_per_topic must be >= 1, got {self.n_keywords_per_topic}")

        # Validate analytics parameters
        if self.outlier_threshold <= 0:
            raise ValueError(f"outlier_threshold must be > 0, got {self.outlier_threshold}")

        # Validate log level
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.log_level.upper() not in valid_log_levels:
            raise ValueError(f"log_level must be one of {valid_log_levels}, got {self.log_level}")

        # Validate log file is not empty
        if not self.log_file:
            raise ValueError("log_file cannot be empty")
