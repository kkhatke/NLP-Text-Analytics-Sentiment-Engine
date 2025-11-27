"""
Sentiment Analyzer Module

This module provides sentiment analysis functionality using positive and negative
word dictionaries to calculate sentiment scores.
"""

import logging
from pathlib import Path
from typing import Dict, List, Set

from src.utils.file_utils import read_text_file


class SentimentAnalyzer:
    """
    Analyzes sentiment of text using positive/negative word dictionaries.

    This class loads positive and negative word lists from dictionary files
    and provides methods to calculate various sentiment metrics including
    positive score, negative score, polarity score, and subjectivity score.
    """

    def __init__(self, dictionary_dir: str = "MasterDictionary"):
        """
        Initialize analyzer with word dictionaries.

        Args:
            dictionary_dir: Directory containing positive/negative word files
        """
        self.dictionary_dir = Path(dictionary_dir)
        self.logger = logging.getLogger(__name__)

        # Load positive and negative word dictionaries
        self.positive_words: Set[str] = self._load_dictionary("positive-words.txt")
        self.negative_words: Set[str] = self._load_dictionary("negative-words.txt")

        self.logger.info(
            f"Loaded {len(self.positive_words)} positive words and "
            f"{len(self.negative_words)} negative words"
        )

    def _load_dictionary(self, filename: str) -> Set[str]:
        """
        Load a word dictionary from a file.

        Args:
            filename: Name of the dictionary file

        Returns:
            Set of words in lowercase
        """
        file_path = self.dictionary_dir / filename

        try:
            content = read_text_file(str(file_path))
            # Split by newlines and convert to lowercase
            words = {word.strip().lower() for word in content.split("\n") if word.strip()}
            self.logger.debug(f"Loaded {len(words)} words from {filename}")
            return words
        except Exception as e:
            self.logger.error(f"Error loading dictionary {filename}: {e}")
            return set()

    def calculate_positive_score(self, words: List[str]) -> int:
        """
        Count positive words in the given word list.

        Args:
            words: List of words to analyze

        Returns:
            Count of positive words
        """
        return sum(1 for word in words if word.lower() in self.positive_words)

    def calculate_negative_score(self, words: List[str]) -> int:
        """
        Count negative words in the given word list.

        Args:
            words: List of words to analyze

        Returns:
            Count of negative words
        """
        return sum(1 for word in words if word.lower() in self.negative_words)

    def calculate_polarity_score(self, positive_score: int, negative_score: int) -> float:
        """
        Calculate polarity score using the formula:
        (Positive Score - Negative Score) / ((Positive Score + Negative Score) + 0.000001)

        Args:
            positive_score: Count of positive words
            negative_score: Count of negative words

        Returns:
            Polarity score rounded to 4 decimal places
        """
        polarity = (positive_score - negative_score) / (
            (positive_score + negative_score) + 0.000001
        )
        return round(polarity, 4)

    def calculate_subjectivity_score(
        self, positive_score: int, negative_score: int, total_words: int
    ) -> float:
        """
        Calculate subjectivity score using the formula:
        (Positive Score + Negative Score) / (Total Words + 0.000001)

        Args:
            positive_score: Count of positive words
            negative_score: Count of negative words
            total_words: Total number of words in cleaned text

        Returns:
            Subjectivity score rounded to 4 decimal places
        """
        subjectivity = (positive_score + negative_score) / (total_words + 0.000001)
        return round(subjectivity, 4)

    def analyze(self, cleaned_words: List[str]) -> Dict[str, float]:
        """
        Calculate all sentiment scores for the given words.

        This method computes positive score, negative score, polarity score,
        and subjectivity score in a single pass.

        Args:
            cleaned_words: List of cleaned words (after stopword removal)

        Returns:
            Dictionary with keys: positive_score, negative_score,
            polarity_score, subjectivity_score
        """
        # Calculate basic scores
        positive_score = self.calculate_positive_score(cleaned_words)
        negative_score = self.calculate_negative_score(cleaned_words)
        total_words = len(cleaned_words)

        # Calculate derived scores
        polarity_score = self.calculate_polarity_score(positive_score, negative_score)
        subjectivity_score = self.calculate_subjectivity_score(
            positive_score, negative_score, total_words
        )

        self.logger.debug(
            f"Sentiment analysis: pos={positive_score}, neg={negative_score}, "
            f"polarity={polarity_score}, subjectivity={subjectivity_score}"
        )

        return {
            "positive_score": float(positive_score),
            "negative_score": float(negative_score),
            "polarity_score": polarity_score,
            "subjectivity_score": subjectivity_score,
        }
