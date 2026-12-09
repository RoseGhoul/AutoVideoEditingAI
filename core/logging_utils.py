"""Structured logging setup for Auto Video Editing AI."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.config import AppConfig


def setup_logging(config: AppConfig, project_root: Path) -> logging.Logger:
    """Configure root package logger with console and optional rotating file output."""
    logger = logging.getLogger("ave")
    level = getattr(logging, config.logging.level, logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if config.logging.log_to_file:
        logs_dir = config.workspace.logs_dir(project_root)
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / config.logging.log_filename
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
