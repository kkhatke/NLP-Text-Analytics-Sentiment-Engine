"""Logging utilities for the text analysis system."""

import logging
import os
from typing import Optional


def setup_logger(name: str, log_file: str, level: str = "INFO") -> logging.Logger:
    """
    Set up logger with file and console handlers.

    Creates a logger with both file and console output, formatted with
    timestamps and log levels. The log file directory is created if it
    doesn't exist.

    Args:
        name: Logger name (typically __name__ of the calling module)
        log_file: Path to log file
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        Configured logger instance

    Raises:
        ValueError: If log level is invalid
    """
    # Validate log level
    valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    level_upper = level.upper()
    if level_upper not in valid_levels:
        raise ValueError(f"Invalid log level: {level}. Must be one of {valid_levels}")

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level_upper))

    # Avoid adding duplicate handlers if logger already exists
    if logger.handlers:
        return logger

    # Create log file directory if it doesn't exist
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    # Create formatter with timestamp and log level
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Create file handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(getattr(logging, level_upper))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level_upper))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
