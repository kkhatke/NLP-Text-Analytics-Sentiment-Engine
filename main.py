#!/usr/bin/env python3
"""
Text Analysis System - Main Entry Point

This script provides a command-line interface for the text analysis system.
It orchestrates web scraping, text processing, sentiment analysis, readability
metrics calculation, ML clustering, topic modeling, and analytics generation.

Usage:
    python main.py
    python main.py --input custom_input.xlsx --output custom_output.xlsx
    python main.py --config config.json
    python main.py --input data.xlsx --output results.xlsx --log-level DEBUG
"""

import argparse
import sys
import os
from pathlib import Path

from src.config.config import Config
from src.pipeline.data_pipeline import DataPipeline


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Text Analysis System - Analyze articles from URLs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings
  python main.py

  # Specify custom input and output files
  python main.py --input my_urls.xlsx --output my_results.xlsx

  # Use a configuration file
  python main.py --config my_config.json

  # Set custom log level
  python main.py --log-level DEBUG

  # Combine options
  python main.py --input data.xlsx --output results.xlsx --config config.json
        """,
    )

    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path to input Excel file with URL_ID and URL columns (default: Input.xlsx)",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path to output Excel file for results (default: Output_completed.xlsx)",
    )

    parser.add_argument(
        "--config", "-c", type=str, default=None, help="Path to JSON configuration file (optional)"
    )

    parser.add_argument(
        "--log-level",
        "-l",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
        help="Logging level (default: INFO)",
    )

    parser.add_argument(
        "--articles-dir",
        type=str,
        default=None,
        help="Directory to save extracted articles (default: files)",
    )

    parser.add_argument(
        "--reports-dir",
        type=str,
        default=None,
        help="Directory to save reports and visualizations (default: reports)",
    )

    parser.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="Number of clusters for K-Means clustering (default: 5)",
    )

    parser.add_argument(
        "--n-topics",
        type=int,
        default=None,
        help="Number of topics for LDA topic modeling (default: 5)",
    )

    return parser.parse_args()


def load_configuration(args: argparse.Namespace) -> Config:
    """
    Load configuration from file or command-line arguments.

    Priority order:
    1. Command-line arguments (highest priority)
    2. Configuration file
    3. Default values (lowest priority)

    Args:
        args: Parsed command-line arguments

    Returns:
        Config: Configuration object

    Raises:
        FileNotFoundError: If config file specified but not found
        ValueError: If configuration is invalid
    """
    # Start with default configuration or load from file
    if args.config:
        print(f"Loading configuration from: {args.config}")
        config = Config.from_file(args.config)
    else:
        config = Config()

    # Override with command-line arguments if provided
    if args.input is not None:
        config.input_excel = args.input

    if args.output is not None:
        config.output_excel = args.output

    if args.log_level is not None:
        config.log_level = args.log_level

    if args.articles_dir is not None:
        config.articles_dir = args.articles_dir

    if args.reports_dir is not None:
        config.reports_dir = args.reports_dir

    if args.n_clusters is not None:
        config.n_clusters = args.n_clusters

    if args.n_topics is not None:
        config.n_topics = args.n_topics

    # Validate configuration
    config.validate()

    return config


def check_dependencies() -> bool:
    """
    Check if required NLTK data is available.

    Provides helpful error message if NLTK data is missing.

    Returns:
        bool: True if all dependencies are available, False otherwise
    """
    try:
        import nltk

        # Check for required NLTK data
        required_data = ["punkt", "stopwords"]
        missing_data = []

        for data_name in required_data:
            try:
                nltk.data.find(
                    f"tokenizers/{data_name}" if data_name == "punkt" else f"corpora/{data_name}"
                )
            except LookupError:
                missing_data.append(data_name)

        if missing_data:
            print("\n" + "=" * 80)
            print("ERROR: Missing required NLTK data")
            print("=" * 80)
            print(f"The following NLTK data packages are missing: {', '.join(missing_data)}")
            print("\nTo download the required data, run:")
            print("  python setup_nltk.py")
            print("\nOr manually download using Python:")
            print("  python -c \"import nltk; nltk.download('punkt'); nltk.download('stopwords')\"")
            print("=" * 80 + "\n")
            return False

        return True

    except ImportError:
        print("\n" + "=" * 80)
        print("ERROR: NLTK library not found")
        print("=" * 80)
        print("Please install required dependencies:")
        print("  pip install -r requirements.txt")
        print("=" * 80 + "\n")
        return False


def validate_input_file(input_path: str) -> bool:
    """
    Validate that input file exists and is accessible.

    Args:
        input_path: Path to input Excel file

    Returns:
        bool: True if file is valid, False otherwise
    """
    if not os.path.exists(input_path):
        print("\n" + "=" * 80)
        print("ERROR: Input file not found")
        print("=" * 80)
        print(f"The specified input file does not exist: {input_path}")
        print("\nPlease ensure:")
        print("  1. The file path is correct")
        print("  2. The file exists in the specified location")
        print("  3. You have read permissions for the file")
        print("=" * 80 + "\n")
        return False

    # Check if it's a file (not a directory)
    if not os.path.isfile(input_path):
        print("\n" + "=" * 80)
        print("ERROR: Input path is not a file")
        print("=" * 80)
        print(f"The specified path is not a file: {input_path}")
        print("=" * 80 + "\n")
        return False

    # Check file extension
    if not input_path.lower().endswith((".xlsx", ".xls")):
        print("\n" + "=" * 80)
        print("WARNING: Input file may not be an Excel file")
        print("=" * 80)
        print(f"The input file does not have .xlsx or .xls extension: {input_path}")
        print("The system will attempt to process it, but errors may occur.")
        print("=" * 80 + "\n")

    return True


def print_configuration(config: Config) -> None:
    """
    Print configuration summary.

    Args:
        config: Configuration object
    """
    print("\n" + "=" * 80)
    print("TEXT ANALYSIS SYSTEM - Configuration")
    print("=" * 80)
    print(f"Input Excel:        {config.input_excel}")
    print(f"Output Excel:       {config.output_excel}")
    print(f"Articles Directory: {config.articles_dir}")
    print(f"Reports Directory:  {config.reports_dir}")
    print(f"Stopwords Dir:      {config.stopwords_dir}")
    print(f"Dictionary Dir:     {config.dictionary_dir}")
    print(f"Number of Clusters: {config.n_clusters}")
    print(f"Number of Topics:   {config.n_topics}")
    print(f"Log Level:          {config.log_level}")
    print(f"Log File:           {config.log_file}")
    print("=" * 80 + "\n")


def main() -> int:
    """
    Main entry point for the text analysis system.

    Parses command-line arguments, loads configuration, validates
    dependencies and input files, initializes the pipeline, and
    executes the analysis.

    Returns:
        int: Exit code (0 for success, 1 for error)
    """
    print("\n" + "=" * 80)
    print("TEXT ANALYSIS SYSTEM")
    print("=" * 80)
    print("Comprehensive text analysis with sentiment scoring, readability metrics,")
    print("ML clustering, topic modeling, and advanced analytics.")
    print("=" * 80 + "\n")

    try:
        # Parse command-line arguments
        args = parse_arguments()

        # Check dependencies
        if not check_dependencies():
            return 1

        # Load configuration
        try:
            config = load_configuration(args)
        except FileNotFoundError as e:
            print("\n" + "=" * 80)
            print("ERROR: Configuration file not found")
            print("=" * 80)
            print(f"{str(e)}")
            print("=" * 80 + "\n")
            return 1
        except ValueError as e:
            print("\n" + "=" * 80)
            print("ERROR: Invalid configuration")
            print("=" * 80)
            print(f"{str(e)}")
            print("\nPlease check your configuration file or command-line arguments.")
            print("=" * 80 + "\n")
            return 1

        # Print configuration
        print_configuration(config)

        # Validate input file
        if not validate_input_file(config.input_excel):
            return 1

        # Initialize pipeline
        print("Initializing pipeline...")
        pipeline = DataPipeline(config)

        # Run pipeline
        print("Starting pipeline execution...\n")
        pipeline.run(input_excel=config.input_excel, output_excel=config.output_excel)

        # Success message
        print("\n" + "=" * 80)
        print("SUCCESS: Pipeline execution completed")
        print("=" * 80)
        print(f"Results saved to: {config.output_excel}")
        print(f"Reports saved to: {config.reports_dir}/")
        print(f"Log file: {config.log_file}")
        print("=" * 80 + "\n")

        return 0

    except KeyboardInterrupt:
        print("\n\n" + "=" * 80)
        print("Pipeline execution interrupted by user")
        print("=" * 80 + "\n")
        return 1

    except FileNotFoundError as e:
        print("\n" + "=" * 80)
        print("ERROR: File not found")
        print("=" * 80)
        print(f"{str(e)}")
        print("\nPlease ensure all required files exist:")
        print("  - Input Excel file")
        print("  - Stopwords directory (data/stopwords/)")
        print("  - Master dictionary directory (data/dictionaries/)")
        print("=" * 80 + "\n")
        return 1

    except ValueError as e:
        print("\n" + "=" * 80)
        print("ERROR: Invalid data or configuration")
        print("=" * 80)
        print(f"{str(e)}")
        print("\nPlease check:")
        print("  - Input Excel file has URL_ID and URL columns")
        print("  - Configuration parameters are valid")
        print("  - Data files are properly formatted")
        print("=" * 80 + "\n")
        return 1

    except Exception as e:
        print("\n" + "=" * 80)
        print("ERROR: Unexpected error occurred")
        print("=" * 80)
        print(f"{type(e).__name__}: {str(e)}")
        print("\nFor detailed error information, check the log file:")
        print(f"  {config.log_file if 'config' in locals() else 'text_analysis.log'}")
        print("\nIf the problem persists, please report this issue with:")
        print("  - The error message above")
        print("  - The log file contents")
        print("  - Your input data (if possible)")
        print("=" * 80 + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
