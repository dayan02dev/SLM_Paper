"""Logging utilities for the medical SLM pipeline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


_loggers: dict[str, logging.Logger] = {}


def get_logger(
    name: str = "medical_slm",
    level: int = logging.INFO,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Get or create a named logger with console and optional file output."""
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file))
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    _loggers[name] = logger
    return logger
