#!/usr/bin/env python3
"""
NLTK Data Setup Script

This script downloads the required NLTK data packages for the text analysis system.
Run this script once after installing the project dependencies.

Usage:
    python setup_nltk.py
"""

import sys


def download_nltk_data():
    """
    Download required NLTK data packages.

    Downloads:
    - punkt: Sentence tokenizer
    - stopwords: Common stopwords for multiple languages

    Returns:
        bool: True if all downloads successful, False otherwise
    """
    try:
        import nltk
    except ImportError:
        print("\n" + "=" * 80)
        print("ERROR: NLTK library not found")
        print("=" * 80)
        print("Please install NLTK first:")
        print("  pip install nltk")
        print("\nOr install all dependencies:")
        print("  pip install -r requirements.txt")
        print("=" * 80 + "\n")
        return False

    print("\n" + "=" * 80)
    print("NLTK Data Setup")
    print("=" * 80)
    print("Downloading required NLTK data packages...")
    print("=" * 80 + "\n")

    # List of required NLTK data packages
    required_packages = [("punkt", "Punkt Sentence Tokenizer"), ("stopwords", "Stopwords Corpus")]

    success = True
    downloaded = []
    failed = []

    for package_name, description in required_packages:
        try:
            print(f"Downloading {description} ({package_name})...")
            nltk.download(package_name, quiet=False)
            downloaded.append(package_name)
            print(f"✓ {description} downloaded successfully\n")
        except Exception as e:
            print(f"✗ Failed to download {description}: {str(e)}\n")
            failed.append(package_name)
            success = False

    # Print summary
    print("=" * 80)
    print("Download Summary")
    print("=" * 80)

    if downloaded:
        print(f"Successfully downloaded: {', '.join(downloaded)}")

    if failed:
        print(f"Failed to download: {', '.join(failed)}")
        print("\nYou can try downloading manually using Python:")
        for package in failed:
            print(f"  python -c \"import nltk; nltk.download('{package}')\"")

    print("=" * 80 + "\n")

    if success:
        print("✓ All NLTK data packages downloaded successfully!")
        print("You can now run the text analysis system.\n")
    else:
        print("✗ Some NLTK data packages failed to download.")
        print("Please check your internet connection and try again.\n")

    return success


def verify_nltk_data():
    """
    Verify that required NLTK data is available.

    Returns:
        bool: True if all required data is available, False otherwise
    """
    try:
        import nltk

        print("\n" + "=" * 80)
        print("Verifying NLTK Data")
        print("=" * 80)

        required_data = [("punkt", "tokenizers/punkt"), ("stopwords", "corpora/stopwords")]

        all_available = True

        for name, path in required_data:
            try:
                nltk.data.find(path)
                print(f"✓ {name}: Available")
            except LookupError:
                print(f"✗ {name}: Not found")
                all_available = False

        print("=" * 80 + "\n")

        if all_available:
            print("✓ All required NLTK data is available!\n")
        else:
            print("✗ Some required NLTK data is missing.\n")

        return all_available

    except ImportError:
        print("\n✗ NLTK library not found\n")
        return False


def main():
    """
    Main entry point for NLTK data setup.

    Returns:
        int: Exit code (0 for success, 1 for error)
    """
    print("\n" + "=" * 80)
    print("TEXT ANALYSIS SYSTEM - NLTK Data Setup")
    print("=" * 80)
    print("This script will download required NLTK data packages.")
    print("=" * 80)

    # Download NLTK data
    success = download_nltk_data()

    if not success:
        return 1

    # Verify installation
    if not verify_nltk_data():
        print("Warning: Verification failed. Some data may not be properly installed.")
        return 1

    print("=" * 80)
    print("Setup Complete!")
    print("=" * 80)
    print("You can now run the text analysis system:")
    print("  python main.py")
    print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
