"""Bounded live-progress reporting for TEMPER logging."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import math
import shutil
import threading
import time
from typing import IO, Literal

PROGRESS_MODES: tuple[str, ...] = ("auto", "plain", "off")
DEFAULT_HEARTBEAT_INTERVAL: float = 60.0
DEFAULT_REFRESH_INTERVAL: float = 0.25

ProgressMode = Literal["auto", "plain", "off"]


def format_elapsed(seconds: float) -> str:
    """Format a non-negative duration as ``HH:MM:SS``.

    Parameters
    ----------
    seconds : float
        Elapsed time in seconds. Negative values are clamped to zero and
        fractional seconds are truncated to whole seconds.

    Returns
    -------
    str
        Zero-padded duration string formatted as ``HH:MM:SS``.
    """
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


@dataclass
class ProgressTask:
    """Mutable state for one progress operation.

    Parameters
    ----------
    manager : ProgressManager
        Progress renderer coordinating status updates and heartbeats for
        this task.
    logger : logging.Logger
        Logger associated with the operation, used for plain-mode
        heartbeat messages.
    description : str
        Concise human-readable summary of the active step.
    total : int or None, optional
        Expected total unit count, or ``None`` for indeterminate tasks.
    unit : str, default "items"
        Label describing the counted items (for example, ``"frames"`` or
        ``"split groups"``).
    completed : int, default 0
        Current number of completed units.
    detail : str or None, optional
        Supplementary status text describing the current item or batch.
    started_at : float, default 0.0
        Monotonic timestamp in seconds when the task started.
    enabled : bool, default False
        Whether live status or periodic heartbeat output is active for
        this task.

    Attributes
    ----------
    manager : ProgressManager
        Progress renderer coordinating status updates and heartbeats for
        this task.
    logger : logging.Logger
        Logger associated with the operation.
    description : str
        Concise human-readable summary of the active step.
    total : int or None
        Expected total unit count, or ``None`` for indeterminate tasks.
    unit : str
        Label describing the counted items.
    completed : int
        Current number of completed units.
    detail : str or None
        Supplementary status text describing the current item or batch.
    started_at : float
        Monotonic timestamp in seconds when the task started.
    enabled : bool
        Whether live status or periodic heartbeat output is active for
        this task.
    """

    manager: ProgressManager = field(repr=False)
    logger: logging.Logger = field(repr=False)
    description: str
    total: int | None = None
    unit: str = "items"
    completed: int = 0
    detail: str | None = None
    started_at: float = 0.0
    enabled: bool = False

    def update(
        self,
        *,
        completed: int | None = None,
        advance: int | None = None,
        detail: str | None = None,
    ) -> None:
        """Update progress without writing one log record per call.

        Parameters
        ----------
        completed : int or None, optional
            Exact new completed count. Mutually exclusive with
            ``advance``.
        advance : int or None, optional
            Increment added to the current completed count. Mutually
            exclusive with ``completed``.
        detail : str or None, optional
            Replacement detail text describing the current sub-step.
            ``None`` leaves the existing detail unchanged.

        Raises
        ------
        ValueError
            If both ``completed`` and ``advance`` are provided, or if the
            resulting completed count is negative.
        """
        if completed is not None and advance is not None:
            raise ValueError("Specify either completed or advance, not both.")
        self.manager.update_task(
            self,
            completed=completed,
            advance=advance,
            detail=detail,
        )

    def advance(self, amount: int = 1, *, detail: str | None = None) -> None:
        """Advance the completed count.

        Parameters
        ----------
        amount : int, default 1
            Number of units to add to ``completed``.
        detail : str or None, optional
            Replacement detail text describing the current sub-step.
            ``None`` leaves the existing detail unchanged.

        Raises
        ------
        ValueError
            If advancing produces a negative completed count.
        """
        self.update(advance=amount, detail=detail)


@dataclass(frozen=True)
class _ProgressSnapshot:
    """Immutable view of the active progress stack at one instant.

    Parameters
    ----------
    logger : logging.Logger
        Logger of the innermost active progress task.
    path : str
        ``" > "``-joined descriptions from the outermost to the
        innermost active task.
    completed : int
        Completed unit count of the innermost active task.
    total : int or None
        Expected total unit count of the innermost active task, or
        ``None`` when indeterminate.
    unit : str
        Unit label of the innermost active task.
    detail : str or None
        Optional detail string of the innermost active task.
    elapsed : float
        Elapsed monotonic seconds since the outermost active task
        started.

    Attributes
    ----------
    logger : logging.Logger
        Logger of the innermost active progress task.
    path : str
        ``" > "``-joined descriptions from the outermost to the
        innermost active task.
    completed : int
        Completed unit count of the innermost active task.
    total : int or None
        Expected total unit count of the innermost active task, or
        ``None`` when indeterminate.
    unit : str
        Unit label of the innermost active task.
    detail : str or None
        Optional detail string of the innermost active task.
    elapsed : float
        Elapsed monotonic seconds since the outermost active task
        started.
    """

    logger: logging.Logger
    path: str
    completed: int
    total: int | None
    unit: str
    detail: str | None
    elapsed: float


class ProgressManager:
    """Coordinate one TTY status line or rate-limited plain heartbeats.

    Parameters
    ----------
    mode : ProgressMode, default "plain"
        Rendering policy: ``"auto"`` uses an in-place terminal line when
        ``stream`` is a TTY and falls back to plain heartbeats
        otherwise; ``"plain"`` emits periodic ``INFO`` log records;
        ``"off"`` disables progress output.
    stream : IO[str] or None, optional
        Output text stream used for in-place TTY status rendering.
    heartbeat_interval : float, default DEFAULT_HEARTBEAT_INTERVAL
        Seconds between periodic plain-mode heartbeat log messages.
    refresh_interval : float, default DEFAULT_REFRESH_INTERVAL
        Maximum seconds between in-place TTY status line redraws.
    """

    def __init__(
        self,
        *,
        mode: ProgressMode = "plain",
        stream: IO[str] | None = None,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        refresh_interval: float = DEFAULT_REFRESH_INTERVAL,
    ) -> None:
        self._validate_config(mode, heartbeat_interval, refresh_interval)
        self._condition: threading.Condition = threading.Condition(
            threading.RLock()
        )
        self._mode: ProgressMode = mode
        self._stream: IO[str] | None = stream
        self._heartbeat_interval: float = float(heartbeat_interval)
        self._refresh_interval: float = float(refresh_interval)
        self._active: list[ProgressTask] = []
        self._thread: threading.Thread | None = None
        self._stop: bool = False
        self._next_heartbeat: float | None = None
        self._last_render_at: float | None = None
        self._last_rendered_width: int = 0
        self._spinner_index: int = 0
        self._tty: bool = self._detect_tty(mode, stream)

    @staticmethod
    def _validate_config(
        mode: ProgressMode,
        heartbeat_interval: float,
        refresh_interval: float,
    ) -> None:
        """Validate progress mode and finite positive refresh/heartbeat intervals.

        Parameters
        ----------
        mode : ProgressMode
            Progress rendering mode to validate.
        heartbeat_interval : float
            Plain-mode heartbeat interval in seconds.
        refresh_interval : float
            TTY redraw throttle interval in seconds.

        Raises
        ------
        ValueError
            If ``mode`` is not in ``PROGRESS_MODES`` or either interval
            is not a finite positive number.
        """
        if mode not in PROGRESS_MODES:
            raise ValueError(
                f"Unsupported progress mode {mode!r}; choose from "
                f"{', '.join(PROGRESS_MODES)}."
            )
        for label, value in (
            ("heartbeat_interval", heartbeat_interval),
            ("refresh_interval", refresh_interval),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"Progress intervals must be finite positive numbers; "
                    f"got {label}={value!r}."
                )

    @staticmethod
    def _detect_tty(mode: ProgressMode, stream: IO[str] | None) -> bool:
        """Return whether in-place TTY status rendering should be used.

        Parameters
        ----------
        mode : ProgressMode
            Selected progress mode. Only ``"auto"`` enables TTY
            detection.
        stream : IO[str] or None
            Candidate text stream to inspect with ``isatty()``.

        Returns
        -------
        bool
            ``True`` when ``mode == "auto"`` and ``stream.isatty()``
            succeeds and returns truthy; ``False`` otherwise.
        """
        if mode != "auto" or stream is None:
            return False
        try:
            return bool(stream.isatty())
        except (AttributeError, OSError):
            return False

    def configure(
        self,
        *,
        mode: ProgressMode,
        stream: IO[str] | None,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        refresh_interval: float = DEFAULT_REFRESH_INTERVAL,
    ) -> None:
        """Reset and configure the renderer before command dispatch.

        Parameters
        ----------
        mode : ProgressMode
            Progress rendering mode (``"auto"``, ``"plain"``, or
            ``"off"``).
        stream : IO[str] or None
            Target stream for TTY detection and in-place status output.
        heartbeat_interval : float, default DEFAULT_HEARTBEAT_INTERVAL
            Finite positive interval in seconds between plain-mode
            heartbeat records.
        refresh_interval : float, default DEFAULT_REFRESH_INTERVAL
            Finite positive interval in seconds between TTY status
            refreshes.

        Raises
        ------
        ValueError
            If ``mode`` is not one of ``PROGRESS_MODES`` or if either
            interval is not a finite positive number.
        """
        self._validate_config(mode, heartbeat_interval, refresh_interval)

        self.close()
        with self._condition:
            self._mode = mode
            self._stream = stream
            self._heartbeat_interval = float(heartbeat_interval)
            self._refresh_interval = float(refresh_interval)
            self._tty = self._detect_tty(mode, stream)
            self._stop = False
            self._next_heartbeat = None
            self._last_render_at = None
            self._last_rendered_width = 0

    def _ensure_thread_locked(self) -> None:
        """Start the background monitor thread if not already running.

        Notes
        -----
        Callers must hold ``self._condition`` before invoking this
        method.
        """
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = False
        thread = threading.Thread(
            target=self._monitor,
            name="temper-progress",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def start_task(
        self,
        logger: logging.Logger,
        description: str,
        *,
        total: int | None,
        unit: str,
        detail: str | None,
    ) -> ProgressTask:
        """Register a progress task when INFO output is enabled.

        Parameters
        ----------
        logger : logging.Logger
            Logger governing whether ``INFO`` progress is enabled and
            receiving plain-mode heartbeats.
        description : str
            Human-readable summary of the task.
        total : int or None
            Non-negative total item count, or ``None`` if indeterminate.
        unit : str
            Name of the counted units.
        detail : str or None
            Initial detail text for the task, or ``None``.

        Returns
        -------
        ProgressTask
            Newly created task. When progress is disabled or ``logger``
            filters out ``INFO`` records, ``task.enabled`` is ``False``
            and no background thread is started.

        Raises
        ------
        ValueError
            If ``total`` is negative or a boolean.
        """
        if total is not None and (isinstance(total, bool) or total < 0):
            raise ValueError("Progress total must be non-negative.")

        task = ProgressTask(
            manager=self,
            logger=logger,
            description=description,
            total=total,
            unit=unit,
            detail=detail,
            started_at=time.monotonic(),
        )
        task.enabled = self._mode != "off" and logger.isEnabledFor(
            logging.INFO
        )
        if not task.enabled:
            return task

        with self._condition:
            if not self._active:
                self._next_heartbeat = (
                    task.started_at + self._heartbeat_interval
                )
            self._active.append(task)
            self._ensure_thread_locked()
            self._condition.notify_all()
        return task

    @staticmethod
    def _apply_task_update(
        task: ProgressTask,
        *,
        completed: int | None,
        advance: int | None,
        detail: str | None,
    ) -> None:
        """Validate and apply an in-place progress update to ``task``.

        Parameters
        ----------
        task : ProgressTask
            Task instance to update.
        completed : int or None
            Replacement completed count, mutually exclusive with
            ``advance``.
        advance : int or None
            Delta added to ``task.completed``, mutually exclusive with
            ``completed``.
        detail : str or None
            Replacement detail text, or ``None`` to keep the existing
            detail.

        Raises
        ------
        ValueError
            If both ``completed`` and ``advance`` are provided, or if
            the resulting completed count would be negative. On error,
            ``task`` is left unmodified.
        """
        if completed is not None and advance is not None:
            raise ValueError("Specify either completed or advance, not both.")
        if completed is not None:
            new_completed = completed
        elif advance is not None:
            new_completed = task.completed + advance
        else:
            new_completed = task.completed
        if new_completed < 0:
            raise ValueError("Progress completed count must be non-negative.")
        if task.total is not None:
            new_completed = min(new_completed, task.total)
        task.completed = new_completed
        if detail is not None:
            task.detail = detail

    def update_task(
        self,
        task: ProgressTask,
        *,
        completed: int | None,
        advance: int | None,
        detail: str | None,
    ) -> None:
        """Update a registered task under the renderer lock.

        Parameters
        ----------
        task : ProgressTask
            Task instance to mutate.
        completed : int or None
            Replacement completed unit count, or ``None`` when
            incrementing via ``advance``. Mutually exclusive with
            ``advance``.
        advance : int or None
            Delta added to ``task.completed``, or ``None`` when setting
            ``completed`` directly. Mutually exclusive with
            ``completed``.
        detail : str or None
            Updated detail string, or ``None`` to keep the current
            ``task.detail``.

        Raises
        ------
        ValueError
            If both ``completed`` and ``advance`` are provided, or if
            the updated completed count would be negative.
        """
        if not task.enabled:
            self._apply_task_update(
                task,
                completed=completed,
                advance=advance,
                detail=detail,
            )
            return

        with self._condition:
            self._apply_task_update(
                task,
                completed=completed,
                advance=advance,
                detail=detail,
            )
            self._condition.notify_all()

    def finish_task(self, task: ProgressTask) -> None:
        """Remove a task and clear a terminal line when the stack
        empties.

        Parameters
        ----------
        task : ProgressTask
            Task completing execution. Ignored if ``task.enabled`` is
            ``False`` or the task is no longer active.
        """
        if not task.enabled:
            return
        with self._condition:
            if task in self._active:
                self._active.remove(task)
            if not self._active:
                self._next_heartbeat = None
                self._last_render_at = None
                self._clear_status_locked()
            self._condition.notify_all()

    def _snapshot_locked(self) -> _ProgressSnapshot | None:
        """Capture the current active progress stack while holding the
        lock.

        Returns
        -------
        _ProgressSnapshot or None
            Snapshot of the innermost active task and total elapsed time
            since the outermost task started, or ``None`` if no task is
            active.
        """
        if not self._active:
            return None
        current = self._active[-1]
        root = self._active[0]
        return _ProgressSnapshot(
            logger=current.logger,
            path=" > ".join(task.description for task in self._active),
            completed=current.completed,
            total=current.total,
            unit=current.unit,
            detail=current.detail,
            elapsed=time.monotonic() - root.started_at,
        )

    @staticmethod
    def _count_text(snapshot: _ProgressSnapshot) -> str:
        """Format the completed/total count and percentage for display.

        Parameters
        ----------
        snapshot : _ProgressSnapshot
            Captured state of the active progress task.

        Returns
        -------
        str
            Human-readable count summary, including percentage when
            ``snapshot.total`` is known.
        """
        if snapshot.total is None:
            return f"{snapshot.completed} {snapshot.unit}"
        if snapshot.total == 0:
            return f"0/0 {snapshot.unit} (100%)"
        percentage = 100.0 * snapshot.completed / snapshot.total
        return (
            f"{snapshot.completed}/{snapshot.total} {snapshot.unit} "
            f"({percentage:.0f}%)"
        )

    def _plain_message(self, snapshot: _ProgressSnapshot) -> str:
        """Build a single-line plain-text heartbeat message.

        Parameters
        ----------
        snapshot : _ProgressSnapshot
            Captured state of the active progress task.

        Returns
        -------
        str
            Semicolon-separated progress summary without carriage
            returns or ANSI escape sequences.
        """
        parts = [
            f"Still {snapshot.path}",
            self._count_text(snapshot),
        ]
        if snapshot.detail:
            parts.append(snapshot.detail)
        parts.append(f"elapsed {format_elapsed(snapshot.elapsed)}")
        return "; ".join(parts)

    def _terminal_message(self, snapshot: _ProgressSnapshot) -> str:
        """Build an interactive terminal status line with bar or
        spinner.

        Parameters
        ----------
        snapshot : _ProgressSnapshot
            Captured state of the active progress task.

        Returns
        -------
        str
            Pipe-separated status line with an ASCII progress bar (when
            ``total`` is positive) or rotating spinner.
        """
        if snapshot.total is None or snapshot.total == 0:
            spinner = "|/-\\"[self._spinner_index % 4]
            self._spinner_index += 1
            lead = spinner
        else:
            fraction = min(1.0, snapshot.completed / snapshot.total)
            width = 16
            filled = round(width * fraction)
            lead = f"[{'#' * filled}{'-' * (width - filled)}]"

        parts = [lead, snapshot.path, self._count_text(snapshot)]
        if snapshot.detail:
            parts.append(snapshot.detail)
        parts.append(f"elapsed {format_elapsed(snapshot.elapsed)}")
        return " | ".join(parts)

    def _clear_status_locked(self) -> None:
        """Erase the current in-place TTY status line if one is visible.

        Notes
        -----
        Callers must hold ``self._condition``. If writing to the stream
        fails, TTY rendering is automatically disabled.
        """
        if (
            not self._tty
            or self._stream is None
            or self._last_rendered_width == 0
        ):
            return
        try:
            self._stream.write("\r" + (" " * self._last_rendered_width) + "\r")
            self._stream.flush()
        except (OSError, ValueError):
            self._tty = False
        self._last_rendered_width = 0

    def _render_snapshot(self, snapshot: _ProgressSnapshot | None) -> None:
        """Write or clear the interactive status line on a TTY stream.

        Parameters
        ----------
        snapshot : _ProgressSnapshot or None
            Snapshot to render, or ``None`` to clear the existing status
            line.
        """
        if not self._tty or self._stream is None:
            return
        with self._condition:
            if snapshot is None:
                self._clear_status_locked()
                return
            text = self._terminal_message(snapshot)
            terminal_width = shutil.get_terminal_size(
                fallback=(100, 24)
            ).columns
            text = text[: max(1, terminal_width - 1)]
            try:
                padding = max(0, self._last_rendered_width - len(text))
                self._stream.write("\r" + text + (" " * padding))
                self._stream.flush()
                self._last_rendered_width = len(text)
            except (OSError, ValueError):
                self._tty = False
                self._last_rendered_width = 0

    @contextmanager
    def suspend_status(self) -> Iterator[None]:
        """Clear and atomically restore status around permanent output.

        Yields
        ------
        None
            Control to the caller while ``self._condition`` is held and
            any in-place TTY status line has been cleared.
        """
        with self._condition:
            self._clear_status_locked()
            try:
                yield
            finally:
                snapshot = self._snapshot_locked()
                self._render_snapshot(snapshot)

    def _monitor(self) -> None:
        """Run the background loop that emits TTY redraws or
        heartbeats."""
        while True:
            action: Literal["render", "heartbeat"] | None = None
            snapshot: _ProgressSnapshot | None = None
            with self._condition:
                if self._stop:
                    return
                if not self._active:
                    self._thread = None
                    return

                if self._tty:
                    now = time.monotonic()
                    if self._last_render_at is not None:
                        remaining = (
                            self._last_render_at + self._refresh_interval - now
                        )
                        if remaining > 0:
                            self._condition.wait(timeout=remaining)
                            continue
                    snapshot = self._snapshot_locked()
                    self._last_render_at = now
                    action = "render"
                else:
                    now = time.monotonic()
                    next_heartbeat = self._next_heartbeat or (
                        now + self._heartbeat_interval
                    )
                    if now < next_heartbeat:
                        self._condition.wait(timeout=next_heartbeat - now)
                        continue
                    snapshot = self._snapshot_locked()
                    self._next_heartbeat = now + self._heartbeat_interval
                    action = "heartbeat"

            if action == "render":
                self._render_snapshot(snapshot)
            elif action == "heartbeat" and snapshot is not None:
                snapshot.logger.info(self._plain_message(snapshot))

    def close(self) -> None:
        """Stop monitoring and clear any active terminal status."""
        thread: threading.Thread | None
        with self._condition:
            self._stop = True
            self._condition.notify_all()
            thread = self._thread
        if (
            isinstance(thread, threading.Thread)
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=max(1.0, self._refresh_interval * 4))
        with self._condition:
            self._clear_status_locked()
            self._active.clear()
            self._thread = None
            self._next_heartbeat = None
            self._last_render_at = None


PROGRESS_MANAGER = ProgressManager()


@contextmanager
def progress_task(
    logger: logging.Logger,
    description: str,
    *,
    total: int | None = None,
    unit: str = "items",
    detail: str | None = None,
    manager: ProgressManager | None = None,
) -> Iterator[ProgressTask]:
    """Track a task without producing a permanent record for every
    update.

    Parameters
    ----------
    logger : logging.Logger
        Logger used to emit start/finish ``DEBUG`` records and periodic
        plain-mode ``INFO`` heartbeats.
    description : str
        Concise summary of the operation being tracked.
    total : int or None, optional
        Expected number of units to process, or ``None`` when the total
        is not known upfront.
    unit : str, default "items"
        Name of the counted units shown in progress messages.
    detail : str or None, optional
        Initial detail string describing the current item or sub-step.
    manager : ProgressManager or None, optional
        Progress manager coordinating updates for this task. Defaults
        to the module-level ``PROGRESS_MANAGER`` when ``None``.

    Yields
    ------
    ProgressTask
        Mutable task handle whose ``update`` and ``advance`` methods
        update the active progress manager state in place.

    Raises
    ------
    ValueError
        If ``total`` is negative.
    """
    active_manager = PROGRESS_MANAGER if manager is None else manager
    task = active_manager.start_task(
        logger,
        description,
        total=total,
        unit=unit,
        detail=detail,
    )
    logger.debug("Started %s.", description)
    started_at = time.monotonic()
    try:
        yield task
    finally:
        active_manager.finish_task(task)
        logger.debug(
            "Finished %s in %s.",
            description,
            format_elapsed(time.monotonic() - started_at),
        )


__all__ = [
    "DEFAULT_HEARTBEAT_INTERVAL",
    "DEFAULT_REFRESH_INTERVAL",
    "PROGRESS_MANAGER",
    "PROGRESS_MODES",
    "ProgressManager",
    "ProgressMode",
    "ProgressTask",
    "format_elapsed",
    "progress_task",
]
