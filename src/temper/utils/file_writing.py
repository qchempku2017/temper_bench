"""Write structured files atomically, format YAML, and coordinate file locks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from typing import Any, TextIO

from ruamel.yaml import YAML


@contextmanager
def store_lock(root: Path) -> Iterator[None]:
    """Exclusively lock a local bundle root until the caller exits.

    This is only an advisory lock. Therefore, all TEMPER job status
    writers must use it to avoid racing.

    Parameters
    ----------
    root : Path
        Store directory. It is created if necessary. All TEMPER writers
        must use this lock; the operating system releases it after a
        process dies.

    Yields
    ------
    None
        Permission to read and change records without another writer
        racing.

    Raises
    ------
    BlockingIOError
        If another TEMPER command holds the lock; retry that command
        later.
    """
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".temper.lock"
    with lock_path.open("a+b") as stream:
        # Adds an exclusive lock file here. If a process acquires the
        # lock, the OS
        # will prohibit any other process that explicitly uses this
        # context manager
        # from acquiring the lock again. Therefore, this other process
        # will raise a BlockingIOError.
        # And any code wrapped in this context manager will not be
        # executed until the lock is released,
        # i.e., the process that holds the lock exits or releases it.
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import errno
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise BlockingIOError(
                    error.errno or errno.EACCES,
                    f"Store lock is held by another process: {lock_path}",
                ) from error
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            # Lock the job store until the caller exits. The lock is
            # released if the process dies.
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def write_json_atomically(path: Path, value: object) -> None:
    """Write JSON through a temporary file before replacing the destination.

    Parameters
    ----------
    path : Path
        Destination to create or replace, whose parent must already exist.
        Relative paths are resolved against the current working directory.
    value : object
        JSON-serializable data, written as UTF-8 with two-space indentation
        and sorted keys. NaN and infinite floating-point values are rejected.

    Raises
    ------
    TypeError
        If the value contains an object that cannot be serialized as JSON.
    ValueError
        If the value contains NaN, infinity, or a circular reference.
    OSError
        If writing, flushing or replacing fails; the previous file is
        retained until the replacement succeeds. Filesystem durability
        still depends on the operating system and storage hardware.

    Notes
    -----
    The temporary file is written in the destination directory and flushed
    and synchronized before replacement. Readers see either the previous
    file or the complete replacement, never a partially written replacement.
    On non-Windows systems, the parent directory is also synchronized after
    replacement; failure at that stage leaves the new file in place.
    Temporary files are removed on exit. This function does not lock out
    other writers; use ``store_lock`` when coordinating changes to the store.
    """
    with atomic_text_writer(path) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


@contextmanager
def atomic_text_writer(path: Path) -> Iterator[TextIO]:
    """Stream UTF-8 text to a temporary file and replace the destination on success.

    Parameters
    ----------
    path : Path
        Output path in an existing directory, relative to the working directory
        unless absolute. Exceptions while writing preserve the previous file.

    Yields
    ------
    TextIO
        Writable text stream with newline-separated records.

    Raises
    ------
    OSError
        If creating, flushing, replacing or synchronizing the output fails.
    """
    descriptor, temporary = tempfile.mkstemp(
        prefix=".temper-", dir=path.parent
    )
    try:
        try:
            stream = os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            )
        except BaseException:
            os.close(descriptor)
            raise
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            dir_descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_descriptor)
            finally:
                os.close(dir_descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)


def dict_to_yaml_text(value: dict[str, Any]) -> str:
    """Serialize a dictionary as readable block-style YAML text.

    Parameters
    ----------
    value : dict[str, Any]
        Mapping containing YAML-serializable keys and values.

    Returns
    -------
    str
        YAML text formatted with block-style mappings, ready to write to a
        UTF-8 text file.
    """
    yaml = YAML()
    yaml.default_flow_style = False
    stream = StringIO()
    yaml.dump(value, stream)
    return stream.getvalue()
