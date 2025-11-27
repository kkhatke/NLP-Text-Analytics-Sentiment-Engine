"""
Readability Calculator Module

This module provides readability analysis functionality including metrics like
Fog Index, average sentence length, syllable counts, and personal pronoun counts.
"""

import logging
import re
from typing import Dict

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize


class ReadabilityCalculator:
    """
    Calculates readability metrics for text.

    This class provides methods to compute various readability metrics including
    average sentence length, percentage of complex words, Fog Index, syllable counts,
    personal pronoun counts, and average word length.
    """

    def __init__(self):
        """
        Initialize ReadabilityCalculator with necessary NLTK resources.

        Downloads required NLTK data if not already present and sets up logging.
        """
        self.logger = logging.getLogger(__name__)

        # Ensure NLTK resources are available
        self._ensure_nltk_resources()

        # Define vowels for syllable and complex word counting
        self.vowels = set("aeiouy")

        # Regex pattern for personal pronouns (case-insensitive)
        # Matches: I, we, my, ours, us (but not "US" as country name)
        self.pronoun_pattern = re.compile(r"\b(I|we|my|ours|us)\b", re.IGNORECASE)

        self.logger.info("ReadabilityCalculator initialized")

    def _ensure_nltk_resources(self) -> None:
        """
        Ensure required NLTK resources are downloaded.

        Downloads 'punkt' tokenizer if not already available.
        """
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            self.logger.info("Downloading NLTK punkt tokenizer...")
            nltk.download("punkt", quiet=True)

    def _count_sentences(self, text: str) -> int:
        """
        Count the number of sentences in text.

        Args:
            text: Text to analyze

        Returns:
            Number of sentences
        """
        if not text or not text.strip():
            return 0

        try:
            sentences = sent_tokenize(text)
            return len(sentences)
        except Exception as e:
            self.logger.error(f"Error counting sentences: {e}")
            return 0

    def _count_words(self, text: str) -> int:
        """
        Count the number of words in text.

        Args:
            text: Text to analyze

        Returns:
            Number of words
        """
        if not text or not text.strip():
            return 0

        try:
            words = word_tokenize(text)
            # Filter out punctuation-only tokens
            words = [w for w in words if w.isalnum()]
            return len(words)
        except Exception as e:
            self.logger.error(f"Error counting words: {e}")
            return 0

    def avg_sentence_length(self, text: str) -> float:
        """
        Calculate average sentence length (words per sentence).

        Args:
            text: Text to analyze

        Returns:
            Average number of words per sentence, or 0 if no sentences
        """
        sentence_count = self._count_sentences(text)
        word_count = self._count_words(text)

        if sentence_count == 0:
            return 0.0

        avg_length = word_count / sentence_count
        return round(avg_length, 2)

    def _is_complex_word(self, word: str) -> bool:
        """
        Check if a word is complex (contains more than 2 vowels).

        Args:
            word: Word to check

        Returns:
            True if word has more than 2 vowels, False otherwise
        """
        if not word:
            return False

        # Count vowels in the word (case-insensitive)
        vowel_count = sum(1 for char in word.lower() if char in self.vowels)
        return vowel_count > 2

    def percentage_complex_words(self, text: str) -> float:
        """
        Calculate percentage of complex words in text.

        Args:
            text: Text to analyze

        Returns:
            Percentage of complex words (0-100), or 0 if no words
        """
        if not text or not text.strip():
            return 0.0

        try:
            words = word_tokenize(text)
            # Filter out punctuation-only tokens
            words = [w for w in words if w.isalnum()]

            if len(words) == 0:
                return 0.0

            complex_count = sum(1 for word in words if self._is_complex_word(word))
            percentage = (complex_count / len(words)) * 100
            return round(percentage, 2)
        except Exception as e:
            self.logger.error(f"Error calculating percentage of complex words: {e}")
            return 0.0

    def fog_index(self, avg_sentence_length: float, percentage_complex: float) -> float:
        """
        Calculate Gunning Fog Index.

        Formula: 0.4 * (Average Sentence Length + Percentage of Complex Words)

        Args:
            avg_sentence_length: Average words per sentence
            percentage_complex: Percentage of complex words

        Returns:
            Fog Index score
        """
        fog = 0.4 * (avg_sentence_length + percentage_complex)
        return round(fog, 2)

    def count_syllables(self, word: str) -> int:
        """
        Count syllables in a word by counting vowel sequences.

        Handles special cases:
        - Words ending in "es" or "ed" are treated as exceptions
        - Consecutive vowels count as one syllable

        Args:
            word: Word to count syllables in

        Returns:
            Number of syllables (minimum 1 for non-empty words)
        """
        if not word:
            return 0

        word_lower = word.lower()

        # Handle exceptions: words ending in "es" or "ed"
        # These endings typically don't add a syllable
        if word_lower.endswith("es") or word_lower.endswith("ed"):
            # Remove the ending for counting
            word_for_counting = word_lower[:-2]
        else:
            word_for_counting = word_lower

        # Count vowel sequences (consecutive vowels count as one)
        syllable_count = 0
        previous_was_vowel = False

        for char in word_for_counting:
            is_vowel = char in self.vowels
            if is_vowel and not previous_was_vowel:
                syllable_count += 1
            previous_was_vowel = is_vowel

        # Every word has at least one syllable
        return max(syllable_count, 1) if word else 0

    def count_personal_pronouns(self, text: str) -> int:
        """
        Count personal pronouns in text using regex pattern.

        Counts: I, we, my, ours, us (case-insensitive)
        Excludes: "US" when it appears as the country name (all caps)

        Args:
            text: Text to analyze

        Returns:
            Count of personal pronouns
        """
        if not text:
            return 0

        # Find all matches
        matches = self.pronoun_pattern.findall(text)

        # Filter out "US" (country name - all caps)
        # Keep "us" (pronoun - lowercase or mixed case)
        filtered_matches = [match for match in matches if not (match == "US" and match.isupper())]

        return len(filtered_matches)

    def avg_word_length(self, text: str) -> float:
        """
        Calculate average word length (characters per word).

        Args:
            text: Text to analyze

        Returns:
            Average number of characters per word, or 0 if no words
        """
        if not text or not text.strip():
            return 0.0

        try:
            words = word_tokenize(text)
            # Filter out punctuation-only tokens
            words = [w for w in words if w.isalnum()]

            if len(words) == 0:
                return 0.0

            total_chars = sum(len(word) for word in words)
            avg_length = total_chars / len(words)
            return round(avg_length, 2)
        except Exception as e:
            self.logger.error(f"Error calculating average word length: {e}")
            return 0.0

    def calculate_metrics(self, text: str) -> Dict[str, float]:
        """
        Calculate all readability metrics for the given text.

        This method orchestrates all metric calculations and returns a comprehensive
        dictionary of readability scores. Handles errors gracefully for each metric.

        Args:
            text: Raw text to analyze

        Returns:
            Dictionary with all readability metrics:
            - avg_sentence_length: Average words per sentence
            - percentage_complex_words: Percentage of complex words
            - fog_index: Gunning Fog Index
            - avg_words_per_sentence: Same as avg_sentence_length (for compatibility)
            - complex_word_count: Total count of complex words
            - word_count: Total word count
            - syllable_per_word: Average syllables per word
            - personal_pronouns: Count of personal pronouns
            - avg_word_length: Average characters per word
        """
        metrics = {}

        try:
            # Basic metrics
            metrics["avg_sentence_length"] = self.avg_sentence_length(text)
            metrics["percentage_complex_words"] = self.percentage_complex_words(text)

            # Fog Index (depends on previous metrics)
            metrics["fog_index"] = self.fog_index(
                metrics["avg_sentence_length"], metrics["percentage_complex_words"]
            )

            # Word count and complex word count
            word_count = self._count_words(text)
            metrics["word_count"] = word_count

            # Calculate complex word count
            try:
                words = word_tokenize(text)
                words = [w for w in words if w.isalnum()]
                complex_count = sum(1 for word in words if self._is_complex_word(word))
                metrics["complex_word_count"] = complex_count
            except Exception as e:
                self.logger.error(f"Error calculating complex word count: {e}")
                metrics["complex_word_count"] = 0

            # Average words per sentence (same as avg_sentence_length)
            metrics["avg_words_per_sentence"] = metrics["avg_sentence_length"]

            # Syllable per word
            try:
                words = word_tokenize(text)
                words = [w for w in words if w.isalnum()]
                if len(words) > 0:
                    total_syllables = sum(self.count_syllables(word) for word in words)
                    metrics["syllable_per_word"] = round(total_syllables / len(words), 2)
                else:
                    metrics["syllable_per_word"] = 0.0
            except Exception as e:
                self.logger.error(f"Error calculating syllables per word: {e}")
                metrics["syllable_per_word"] = 0.0

            # Personal pronouns
            metrics["personal_pronouns"] = self.count_personal_pronouns(text)

            # Average word length
            metrics["avg_word_length"] = self.avg_word_length(text)

            self.logger.debug(f"Calculated readability metrics: {metrics}")

        except Exception as e:
            self.logger.error(f"Error calculating readability metrics: {e}")
            # Return default values on error
            metrics = {
                "avg_sentence_length": 0.0,
                "percentage_complex_words": 0.0,
                "fog_index": 0.0,
                "avg_words_per_sentence": 0.0,
                "complex_word_count": 0,
                "word_count": 0,
                "syllable_per_word": 0.0,
                "personal_pronouns": 0,
                "avg_word_length": 0.0,
            }

        return metrics
