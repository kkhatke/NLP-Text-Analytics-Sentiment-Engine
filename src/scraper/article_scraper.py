"""Article scraper module for extracting content from URLs."""

import logging
import os
from typing import Dict, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from ..utils.file_utils import ensure_directory, write_text_file
from ..utils.logger import setup_logger


class ArticleScraper:
    """Scrapes articles from URLs and saves content to text files."""

    def __init__(
        self,
        output_dir: str = "files",
        headers: Optional[Dict[str, str]] = None,
        log_file: str = "text_analysis.log",
    ):
        """
        Initialize the scraper.

        Sets up the output directory for saving articles and configures
        HTTP headers for web requests. Initializes logging for tracking
        scraping operations.

        Args:
            output_dir: Directory to save extracted articles
            headers: HTTP headers for requests (default: user-agent header)
            log_file: Path to log file for scraping operations
        """
        self.output_dir = output_dir

        # Set up output directory
        ensure_directory(self.output_dir)

        # Set default headers if none provided
        if headers is None:
            self.headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }
        else:
            self.headers = headers

        # Initialize logger
        self.logger = setup_logger(name=__name__, log_file=log_file, level="INFO")

        self.logger.info(f"ArticleScraper initialized with output directory: {self.output_dir}")

    def scrape_article(self, url: str, url_id: int) -> bool:
        """
        Scrape a single article and save to file.

        Fetches the article from the URL, extracts title and content,
        and saves to a text file named {url_id}.txt.

        Args:
            url: Article URL to scrape
            url_id: Unique identifier for the article

        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info(f"Scraping article {url_id} from {url}")

            # Send HTTP request
            response = requests.get(url, headers=self.headers, timeout=30)
            response.raise_for_status()

            # Parse HTML
            soup = BeautifulSoup(response.content, "html.parser")

            # Extract title and content
            title = self._extract_title(soup)
            content = self._extract_content(soup)

            # Combine title and content
            article_text = f"{title}\n\n{content}"

            # Save to file
            self._save_to_file(url_id, article_text)

            self.logger.info(f"Successfully scraped article {url_id}")
            return True

        except requests.exceptions.RequestException as e:
            self.logger.error(f"HTTP error scraping article {url_id} from {url}: {str(e)}")
            return False
        except Exception as e:
            self.logger.error(f"Error scraping article {url_id} from {url}: {str(e)}")
            return False

    def _extract_title(self, soup: BeautifulSoup) -> str:
        """
        Extract article title using BeautifulSoup.

        Tries multiple common title selectors in order of preference:
        1. <h1> tag
        2. <title> tag
        3. meta property="og:title"
        4. First heading found

        Args:
            soup: BeautifulSoup object of the parsed HTML

        Returns:
            Extracted title or "Untitled" if not found
        """
        # Try h1 tag first
        h1 = soup.find("h1")
        if h1 and h1.get_text(strip=True):
            return h1.get_text(strip=True)

        # Try title tag
        title_tag = soup.find("title")
        if title_tag and title_tag.get_text(strip=True):
            return title_tag.get_text(strip=True)

        # Try Open Graph title
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            return og_title.get("content").strip()

        # Try any heading tag
        for tag in ["h2", "h3", "h4", "h5", "h6"]:
            heading = soup.find(tag)
            if heading and heading.get_text(strip=True):
                return heading.get_text(strip=True)

        return "Untitled"

    def _extract_content(self, soup: BeautifulSoup) -> str:
        """
        Extract article body text.

        Attempts to find the main article content using common selectors
        for article containers. Falls back to extracting all paragraph text
        if specific article containers are not found.

        Args:
            soup: BeautifulSoup object of the parsed HTML

        Returns:
            Extracted article content
        """
        # Try common article content selectors
        content_selectors = [
            "article",
            {"class": "article-content"},
            {"class": "post-content"},
            {"class": "entry-content"},
            {"class": "content"},
            {"id": "article-body"},
            {"id": "content"},
            {"class": "td-post-content"},
            {"class": "tdb-block-inner"},
        ]

        for selector in content_selectors:
            if isinstance(selector, str):
                article = soup.find(selector)
            else:
                article = soup.find("div", selector)

            if article:
                # Extract text from paragraphs within the article
                paragraphs = article.find_all("p")
                if paragraphs:
                    text = "\n\n".join(
                        p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)
                    )
                    if text:
                        return text

        # Fallback: extract all paragraph text
        paragraphs = soup.find_all("p")
        if paragraphs:
            text = "\n\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
            if text:
                return text

        # Last resort: get all text from body
        body = soup.find("body")
        if body:
            return body.get_text(separator="\n", strip=True)

        return ""

    def _save_to_file(self, url_id: int, content: str) -> None:
        """
        Write article to text file.

        Saves the article content to a file named {url_id}.txt in the
        output directory.

        Args:
            url_id: Unique identifier for the article
            content: Article content to save

        Raises:
            IOError: If file cannot be written
        """
        file_path = os.path.join(self.output_dir, f"{url_id}.txt")
        write_text_file(file_path, content)
        self.logger.debug(f"Saved article {url_id} to {file_path}")

    def scrape_from_excel(self, excel_path: str) -> Dict[int, bool]:
        """
        Scrape all articles from an Excel file.

        Reads the Excel file containing URL_ID and URL columns, then
        scrapes each article. Continues processing even if individual
        articles fail, logging all errors and providing summary statistics.

        Args:
            excel_path: Path to input Excel file with URL_ID and URL columns

        Returns:
            Dictionary mapping URL_ID to success status (True/False)

        Raises:
            FileNotFoundError: If Excel file doesn't exist
            ValueError: If Excel file doesn't have required columns
        """
        self.logger.info(f"Starting batch scraping from {excel_path}")

        # Read Excel file
        try:
            df = pd.read_excel(excel_path)
        except FileNotFoundError:
            self.logger.error(f"Excel file not found: {excel_path}")
            raise
        except Exception as e:
            self.logger.error(f"Error reading Excel file {excel_path}: {str(e)}")
            raise

        # Validate required columns
        required_columns = ["URL_ID", "URL"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            error_msg = f"Excel file missing required columns: {missing_columns}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)

        # Initialize results dictionary
        results = {}
        success_count = 0
        failure_count = 0
        failed_urls = []

        # Process each article
        total_articles = len(df)
        self.logger.info(f"Found {total_articles} articles to scrape")

        for idx, row in df.iterrows():
            url_id = row["URL_ID"]
            url = row["URL"]

            # Scrape article
            success = self.scrape_article(url, url_id)
            results[url_id] = success

            if success:
                success_count += 1
            else:
                failure_count += 1
                failed_urls.append((url_id, url))

            # Log progress every 10 articles
            if (idx + 1) % 10 == 0:
                self.logger.info(f"Progress: {idx + 1}/{total_articles} articles processed")

        # Log summary statistics
        self.logger.info(
            f"Batch scraping completed: {success_count} successful, {failure_count} failed"
        )

        if failed_urls:
            self.logger.warning(f"Failed URLs ({len(failed_urls)}):")
            for url_id, url in failed_urls:
                self.logger.warning(f"  - URL_ID {url_id}: {url}")

        return results
