"""Logging utilities."""

import logging
import os
import re
import sys
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager

LOG_FORMAT = "format=%(asctime)s loglevel=%(levelname)-6s logger=%(name)s %(funcName)s() L%(lineno)-4d %(message)s"
# DETAILED_LOG_FORMAT = "format=%(asctime)s loglevel=%(levelname)-6s logger=%(name)s %(funcName)s() L%(lineno)-4d %(message)s   call_trace=%(pathname)s L%(lineno)-4d"  # noqa


def get_logger(name: str) -> logging.Logger:
    """Get a logger with a console handler."""
    this_logger = logging.getLogger(name)
    log_level = os.environ.get("RSLEARN_LOGLEVEL", "INFO")
    if not this_logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_formatter = logging.Formatter(LOG_FORMAT)
        console_handler.setFormatter(console_formatter)
        this_logger.addHandler(console_handler)

    this_logger.setLevel(log_level)
    this_logger.propagate = True
    return this_logger


def redact_remote_error(message: str) -> str:
    """Remove URLs and credential fields from remote raster diagnostics."""
    message = re.sub(r"(?i)(?:https?|ftp|az|s3)://[^\s<>\"']+", "[URL]", message)
    # GDAL sometimes reports only the file name with its original query string.
    message = re.sub(r"(?i)(\.tiff?)\?[^\s<>\"']+", r"\1?[QUERY]", message)
    message = re.sub(
        r"(?im)\b(?:authorization|x-api-key|proxy-authorization)\s*[:=][^\r\n]+",
        "[AUTH HEADER]",
        message,
    )
    return re.sub(
        r"(?i)\b(?:sig|signature|token|access_token|subscription-key|password|"
        r"client_secret|x-amz-[a-z-]+)\s*=\s*[^\s&<>\"']+",
        "[CREDENTIAL]",
        message,
    )


@contextmanager
def capture_rasterio_errors() -> Iterator[deque[str]]:
    """Collect CPL diagnostics on the calling thread without logging raw URLs."""
    diagnostics: deque[str] = deque(maxlen=12)
    thread = threading.get_ident()
    rasterio_loggers = [
        logging.getLogger(f"rasterio.{name}")
        for name in ("_env", "_err", "_io", "_base")
    ]

    def capture(record: logging.LogRecord) -> bool:
        if record.thread != thread:
            return True
        if record.levelno >= logging.WARNING:
            message = redact_remote_error(record.getMessage())
            if message not in diagnostics:
                diagnostics.append(message)
        # Raw GDAL records can contain signed asset URLs, including at DEBUG.
        return False

    for logger in rasterio_loggers:
        logger.addFilter(capture)
    try:
        yield diagnostics
    finally:
        for logger in rasterio_loggers:
            logger.removeFilter(capture)


def describe_remote_error(exc: BaseException) -> list[str]:
    """Return sanitized messages from an exception and its chained causes."""
    messages = []
    seen = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        messages.append(f"{type(cause).__name__}: {redact_remote_error(str(cause))}")
        cause = cause.__cause__ or cause.__context__
    return messages
