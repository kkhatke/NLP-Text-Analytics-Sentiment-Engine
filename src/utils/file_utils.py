"""File utilities for the text analysis system."""

import os
from typing import Optional


def read_text_file(file_path: str, encoding: str = "utf-8") -> str:
    """
    Read text file with encoding error handling.

    Attempts to read the file with the specified encoding. If that fails,
    tries common alternative encodings (latin-1, cp1252) before raising
    an error.

    Args:
        file_path: Path to the text file
        encoding: Primary encoding to use (default: utf-8)

    Returns:
        Content of the file as a string

    Raises:
        FileNotFoundError: If file doesn't exist
        IOError: If file cannot be read with any encoding
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Try primary encoding
    try:
        with open(file_path, "r", encoding=encoding) as f:
            return f.read()
    except UnicodeDecodeError:
        pass

    # Try alternative encodings
    alternative_encodings = ["latin-1", "cp1252", "iso-8859-1"]
    for alt_encoding in alternative_encodings:
        try:
            with open(file_path, "r", encoding=alt_encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue

    # If all encodings fail, raise error
    raise IOError(
        f"Failed to read file {file_path} with encodings: "
        f"{encoding}, {', '.join(alternative_encodings)}"
    )


def write_text_file(file_path: str, content: str, encoding: str = "utf-8") -> None:
    """
    Write text file with directory creation.

    Creates the parent directory if it doesn't exist, then writes
    the content to the file.

    Args:
        file_path: Path to the text file
        content: Content to write
        encoding: Encoding to use (default: utf-8)

    Raises:
        IOError: If file cannot be written
    """
    # Create directory if it doesn't exist
    directory = os.path.dirname(file_path)
    if directory:
        ensure_directory(directory)

    try:
        with open(file_path, "w", encoding=encoding) as f:
            f.write(content)
    except Exception as e:
        raise IOError(f"Failed to write file {file_path}: {str(e)}")


def ensure_directory(dir_path: str) -> None:
    """
    Create directory if it doesn't exist.

    Creates the directory and any necessary parent directories.
    Does nothing if the directory already exists.

    Args:
        dir_path: Path to the directory

    Raises:
        OSError: If directory cannot be created
    """
    if not dir_path:
        return

    try:
        os.makedirs(dir_path, exist_ok=True)
    except Exception as e:
        raise OSError(f"Failed to create directory {dir_path}: {str(e)}")
