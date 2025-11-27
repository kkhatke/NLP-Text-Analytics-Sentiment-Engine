"""Text cleaning and preprocessing module."""

import os
import re
import logging
from typing import List, Set

from nltk.tokenize import word_tokenize


class TextCleaner:
    """Cleans and preprocesses text for analysis."""

    def __init__(self, stopwords_dir: str = "StopWords"):
        """
        Initialize the cleaner with stopwords.

        Args:
            stopwords_dir: Directory containing stopword files
        """
        self.stopwords_dir = stopwords_dir
        self.logger = logging.getLogger(__name__)
        self.stopwords = self.load_stopwords()
        self.logger.info(f"Loaded {len(self.stopwords)} unique stopwords")

    def load_stopwords(self) -> Set[str]:
        """
        Load and combine all stopword files.

        Returns:
            Set of stopwords (lowercase)
        """
        stopwords = set()

        # List of stopword files to load
        stopword_files = [
            "StopWords_Auditor.txt",
            "StopWords_Currencies.txt",
            "StopWords_DatesandNumbers.txt",
            "StopWords_Generic.txt",
            "StopWords_GenericLong.txt",
            "StopWords_Geographic.txt",
            "StopWords_Names.txt",
        ]

        for filename in stopword_files:
            file_path = os.path.join(self.stopwords_dir, filename)
            try:
                words = self._load_stopword_file(file_path)
                stopwords.update(words)
                self.logger.debug(f"Loaded {len(words)} words from {filename}")
            except Exception as e:
                self.logger.error(f"Error loading {filename}: {e}")

        return stopwords

    def _load_stopword_file(self, file_path: str) -> Set[str]:
        """
        Load individual stopword file.

        Args:
            file_path: Path to stopword file

        Returns:
            Set of stopwords from the file
        """
        words = set()

        # Try different encodings to handle special characters
        encodings = ["utf-8", "latin-1", "iso-8859-1", "cp1252"]

        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    for line in f:
                        # Remove pipe character and everything after it (for currency file)
                        line = line.split("|")[0].strip()
                        if line:
                            # Convert to lowercase and add to set
                            words.add(line.lower())
                break  # Successfully read file, exit encoding loop
            except (UnicodeDecodeError, FileNotFoundError) as e:
                if encoding == encodings[-1]:  # Last encoding attempt
                    raise e
                continue

        return words

    def clean_text(self, text: str) -> List[str]:
        """
        Clean text by removing punctuation and stopwords.

        Args:
            text: Raw text to clean

        Returns:
            List of cleaned words
        """
        # Tokenize the text
        tokens = self.tokenize(text)

        # Remove punctuation
        tokens = self._remove_punctuation(tokens)

        # Filter stopwords
        cleaned_words = self._filter_stopwords(tokens)

        return cleaned_words

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        try:
            tokens = word_tokenize(text)
            return tokens
        except Exception as e:
            self.logger.error(f"Error tokenizing text: {e}")
            # Fallback to simple split if NLTK fails
            return text.split()

    def _remove_punctuation(self, tokens: List[str]) -> List[str]:
        """
        Remove punctuation from tokens.

        Uses regex to filter tokens, keeping only those that contain
        alphanumeric characters.

        Args:
            tokens: List of tokens

        Returns:
            List of tokens without punctuation
        """
        # Regex pattern to match only alphanumeric characters
        pattern = re.compile(r"^[a-zA-Z0-9]+$")

        # Keep only tokens that contain alphanumeric characters
        cleaned_tokens = [token for token in tokens if pattern.match(token)]

        return cleaned_tokens

    def _filter_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens: List of tokens

        Returns:
            List of tokens without stopwords
        """
        # Case-insensitive matching
        filtered_tokens = [token for token in tokens if token.lower() not in self.stopwords]

        return filtered_tokens
