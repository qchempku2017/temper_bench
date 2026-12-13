"""CLI logging configuration and formatting for TEMPER."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
import sys
from typing import IO

from temper.logging._progress import (
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_REFRESH_INTERVAL,
    PROGRESS_MANAGER,
    ProgressManager,
    ProgressMode,
)

LOG_LEVEL_NAMES: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR")

_WARNING_RECORD = re.compile(
    r"^(?P<filename>.*):(?P<lineno>\d+): "
    r"(?P<category>[A-Za-z_][\w.]*Warning): ?(?P<body>.*)$",
    flags=re.DOTALL,
)


def normalize_log_level(value: str | int) -> int:
    """Return a supported numeric logging level.

    Parameters
    ----------
    value : str or int
        Case-insensitive level name from ``LOG_LEVEL_NAMES`` (with
        optional surrounding whitespace) or the corresponding standard
        ``logging`` integer constant. Boolean values are rejected.

    Returns
    -------
    int
        Numeric logging level (``logging.DEBUG``, ``logging.INFO``,
        ``logging.WARNING``, or ``logging.ERROR``).

    Raises
    ------
    TypeError
        If ``value`` is neither a ``str`` nor an ``int``.
    ValueError
        If ``value`` is a boolean or does not match one of the supported
        TEMPER logging levels.
    """
    if isinstance(value, bool):
        raise ValueError(f"Unsupported logging level: {value!r}.")
    if isinstance(value, int):
        if value in {
            logging.DEBUG,
            logging.INFO,
            logging.WARNING,
            logging.ERROR,
        }:
            return value
        raise ValueError(f"Unsupported logging level: {value}.")
    if not isinstance(value, str):
        raise TypeError(
            f"Logging level must be a str or int, got {type(value).__name__}."
        )

    normalized = value.strip().upper()
    if normalized not in LOG_LEVEL_NAMES:
        raise ValueError(
            f"Unsupported logging level {value!r}; choose from "
            f"{', '.join(LOG_LEVEL_NAMES)}."
        )
    return int(getattr(logging, normalized))


class TemperFormatter(logging.Formatter):
    """Render concise user records and source-rich debug records.

    Parameters
    ----------
    developer_detail : bool, default False
        When ``True``, include source file and line numbers on captured
        warning messages in addition to ``DEBUG`` records.

    Attributes
    ----------
    developer_detail : bool
        Whether captured warnings include source file and line numbers.
    """

    def __init__(self, *, developer_detail: bool = False) -> None:
        super().__init__()
        self.developer_detail: bool = developer_detail

    def _message(self, record: logging.LogRecord) -> str:
        """Extract and clean the display message for one log record.

        Parameters
        ----------
        record : logging.LogRecord
            Record being formatted. Records from ``py.warnings`` are
            stripped of their raw traceback and file-path prefix unless
            ``developer_detail`` is enabled.

        Returns
        -------
        str
            Cleaned message string without trailing whitespace.
        """
        message = record.getMessage().rstrip()
        if record.name != "py.warnings":
            return message

        match = _WARNING_RECORD.match(message)
        if match is None:
            return message

        body_lines = match.group("body").splitlines()
        if len(body_lines) > 1 and body_lines[-1].startswith("  "):
            body_lines = body_lines[:-1]
        body = "\n".join(line.rstrip() for line in body_lines).strip()
        category = match.group("category")
        cleaned = f"{category}: {body}" if body else f"{category}:"
        if self.developer_detail:
            filename = Path(match.group("filename")).name
            cleaned += f" ({filename}:{match.group('lineno')})"
        return cleaned

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record with local timestamp, level, and aligned
        lines.

        Parameters
        ----------
        record : logging.LogRecord
            Record to render. ``DEBUG`` records include millisecond
            timestamps and ``logger:lineno`` provenance.

        Returns
        -------
        str
            Formatted single- or multi-line log string without a
            trailing newline.
        """
        timestamp = datetime.fromtimestamp(record.created).astimezone()
        if record.levelno == logging.DEBUG:
            time_text = timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        else:
            time_text = timestamp.strftime("%Y-%m-%d %H:%M:%S")

        prefix = f"{time_text} | {record.levelname:<7}"
        if record.levelno == logging.DEBUG:
            prefix += f" | {record.name}:{record.lineno}"

        message = self._message(record)
        continuation = " " * (len(prefix) + 3)
        rendered_message = ("\n" + continuation).join(message.splitlines())
        rendered = f"{prefix} | {rendered_message}"

        if record.exc_info:
            exception_text = self.formatException(record.exc_info)
            rendered += "\n" + ("\n" + continuation).join(
                exception_text.splitlines()
            )
        return rendered


class ProgressAwareStreamHandler(logging.StreamHandler[IO[str]]):
    """A stream handler that does not corrupt an in-place progress
    line.

    Parameters
    ----------
    stream : IO[str]
        Destination text stream for formatted log records.
    manager : ProgressManager
        Progress renderer whose status line is suspended around each
        emitted record.
    """

    def __init__(self, stream: IO[str], manager: ProgressManager) -> None:
        super().__init__(stream)
        self._progress_manager: ProgressManager = manager
        self._temper_owned_handler: bool = True

    def emit(self, record: logging.LogRecord) -> None:
        """Write one log record while any in-place progress status is
        suspended.

        Parameters
        ----------
        record : logging.LogRecord
            Log record to format and write to the underlying stream.
        """
        # Hold the renderer lock across the permanent write so the
        # monitor
        # cannot redraw halfway through a log record.
        with self._progress_manager.suspend_status():
            super().emit(record)


def configure_cli_logging(
    level: str | int = "INFO",
    *,
    progress_mode: ProgressMode = "auto",
    stream: IO[str] | None = None,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    refresh_interval: float = DEFAULT_REFRESH_INTERVAL,
) -> None:
    """Configure TEMPER logging once for a command-line invocation.

    Parameters
    ----------
    level : str or int, default "INFO"
        Minimum severity level for ``temper`` and captured warnings.
        Accepts any level name in ``LOG_LEVEL_NAMES`` or its numeric
        ``logging`` value.
    progress_mode : ProgressMode, default "auto"
        Live progress policy: ``"auto"``, ``"plain"``, or ``"off"``.
    stream : IO[str] or None, optional
        Output stream for both log records and TTY progress. ``None``
        selects ``sys.stderr``.
    heartbeat_interval : float, default DEFAULT_HEARTBEAT_INTERVAL
        Positive interval in seconds between plain-mode progress
        heartbeat records.
    refresh_interval : float, default DEFAULT_REFRESH_INTERVAL
        Positive interval in seconds between TTY status line redraws.

    Raises
    ------
    TypeError
        If ``level`` is not a ``str`` or ``int``.
    ValueError
        If ``level`` or ``progress_mode`` is unsupported, or if either
        progress interval is not a finite positive number.
    """
    stream = sys.stderr if stream is None else stream
    numeric_level = normalize_log_level(level)
    PROGRESS_MANAGER.configure(
        mode=progress_mode,
        stream=stream,
        heartbeat_interval=heartbeat_interval,
        refresh_interval=refresh_interval,
    )

    handler = ProgressAwareStreamHandler(stream, PROGRESS_MANAGER)
    handler.setLevel(numeric_level)
    handler.setFormatter(
        TemperFormatter(developer_detail=numeric_level == logging.DEBUG)
    )

    closed_handlers: set[logging.Handler] = set()
    for logger_name in ("temper", "py.warnings"):
        configured_logger = logging.getLogger(logger_name)
        for existing in list(configured_logger.handlers):
            if getattr(existing, "_temper_owned_handler", False):
                configured_logger.removeHandler(existing)
                if existing not in closed_handlers:
                    existing.close()
                    closed_handlers.add(existing)
        configured_logger.addHandler(handler)
        configured_logger.setLevel(numeric_level)
        configured_logger.propagate = False

    logging.captureWarnings(True)


def shutdown_progress() -> None:
    """Clear progress and restore logging state owned by the CLI.

    Stops the background progress monitor, clears any active terminal
    status line, disables warning capture, removes and closes handlers
    installed by ``configure_cli_logging``, and resets ``temper`` and
    ``py.warnings`` logger levels and propagation.
    """
    PROGRESS_MANAGER.close()
    logging.captureWarnings(False)
    closed_handlers: set[logging.Handler] = set()
    for logger_name in ("temper", "py.warnings"):
        configured_logger = logging.getLogger(logger_name)
        for existing in list(configured_logger.handlers):
            if getattr(existing, "_temper_owned_handler", False):
                configured_logger.removeHandler(existing)
                if existing not in closed_handlers:
                    existing.close()
                    closed_handlers.add(existing)
        configured_logger.setLevel(logging.NOTSET)
        configured_logger.propagate = True


__all__ = [
    "LOG_LEVEL_NAMES",
    "ProgressAwareStreamHandler",
    "TemperFormatter",
    "configure_cli_logging",
    "normalize_log_level",
    "shutdown_progress",
]
