"""Logging utilities for the pathology pipeline project."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def get_logger(name: str, log_file: Optional[str | Path] = None) -> logging.Logger:
    """Create and configure a logger instance.

    Args:
        name: Logger name.
        log_file: Optional path to a log file. If provided, logs will also be
            written to this file.

    Returns:
        A configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_path = Path(log_file).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


# MỚI (QA/SEC 2026-11-28, SEC-10): third-party loggers whose messages name the input file, e.g. tifffile:
# "<tifffile.TiffFile 'name.ome.tif'> OME series raised ParseError(...)" (on stderr through logging's last
# resort handler when the process configured none).
LIBRARY_LOGGERS_REDACTED: tuple[str, ...] = ("tifffile",)


class LibraryLogRedactionFilter(logging.Filter):
    """Rewrite a library record through ``privacy.sanitize_text`` before any handler formats it.

    Level, logger name and the record itself are kept, so the diagnostic stays visible; file names,
    paths and identifiers in the message, traceback and stack text are masked. Never raises: if the
    redaction itself fails, the message is replaced (fail closed).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            from src.utils.privacy import sanitize_text  # lazy: privacy stays importable without this module

            try:
                message = record.getMessage()
            except Exception:
                message = str(record.msg)
            record.msg, record.args = sanitize_text(message).text, None
            if record.exc_info:
                record.exc_text = sanitize_text(logging.Formatter().formatException(record.exc_info)).text
            elif record.exc_text:
                record.exc_text = sanitize_text(record.exc_text).text
            if record.stack_info:
                record.stack_info = sanitize_text(record.stack_info).text
        except Exception:
            record.msg, record.args = "[library log message redacted]", None
            record.exc_info, record.exc_text, record.stack_info = None, None, None
        return True


def redact_library_logs() -> None:
    """Attach the filter once to every logger in ``LIBRARY_LOGGERS_REDACTED`` (idempotent).

    Logger filters run before handlers and before logging's last-resort stderr output. Installed when
    this module is imported; modules that parse TIFF/OME headers without importing it call this too.
    """
    for name in LIBRARY_LOGGERS_REDACTED:
        library = logging.getLogger(name)
        if not any(isinstance(item, LibraryLogRedactionFilter) for item in library.filters):
            library.addFilter(LibraryLogRedactionFilter())


redact_library_logs()
