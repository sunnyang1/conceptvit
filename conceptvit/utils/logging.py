"""Rich-based logging utilities for ConceptViT."""

from __future__ import annotations

import logging
import sys
from typing import Any

from rich.console import Console
from rich.logging import RichHandler
from rich.text import Text


class _RichConsoleHandler(RichHandler):
    """Extended RichHandler with consistent formatting for ConceptViT."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        console = Console(stderr=True, force_terminal=True)
        kwargs.setdefault("console", console)
        kwargs.setdefault("show_time", True)
        kwargs.setdefault("show_path", True)
        kwargs.setdefault("rich_tracebacks", True)
        kwargs.setdefault("tracebacks_show_locals", True)
        kwargs.setdefault("omit_repeated_times", False)
        super().__init__(*args, **kwargs)

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record with custom styling per severity level."""
        if record.levelno == logging.DEBUG:
            record.msg = f"[dim]{record.msg}[/dim]"
        elif record.levelno == logging.WARNING:
            record.msg = f"[yellow]{record.msg}[/yellow]"
        elif record.levelno == logging.ERROR:
            record.msg = f"[bold red]{record.msg}[/bold red]"
        elif record.levelno == logging.CRITICAL:
            record.msg = f"[bold white on red]{record.msg}[/bold white on red]"
        super().emit(record)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a ``logging.Logger`` configured with a RichHandler.

    Parameters
    ----------
    name:
        Logger name (typically ``__name__``).
    level:
        Minimum logging level. Default is ``INFO``.

    Returns
    -------
    logging.Logger
        A logger instance with rich console output, tracebacks, and
        per-level color formatting.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = _RichConsoleHandler(
            log_time_format="[%Y-%m-%d %H:%M:%S]",
        )
        handler.setLevel(level)

        fmt_string = "%(name)s — %(message)s"
        formatter = logging.Formatter(fmt_string)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # Propagate to root only if no parent handler exists; avoid duplicate logs.
    logger.propagate = False
    return logger
