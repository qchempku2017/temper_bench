"""Read and verify scientific inputs without retaining file contents in
memory."""

from __future__ import annotations

import hashlib
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

_VERIFICATION_CACHE: ContextVar[dict[Path, tuple[str, bool]] | None] = ContextVar(
    "dataset_checks", default=None
)


def get_verification_cache() -> dict[Path, tuple[str, bool]] | None:
    """Return the dataset checks shared by the current operation.

    Returns
    -------
    dict[Path, tuple[str, bool]] or None
        Each resolved path maps to its SHA-256 digest and whether every
        frame has stress labels. Outside `cache_dataset_hashes`, return None.
    """
    return _VERIFICATION_CACHE.get()


@contextmanager
def cache_dataset_hashes() -> Iterator[dict[Path, tuple[str, bool]]]:
    """Share checksums and stress availability while split files are unchanged.

    Several training sizes can refer to the same test file. Reading its
    stress labels requires walking through all the atom rows, even when
    its checksum is already known. Keep both results for the duration of
    one command. Copying still checks the bytes as they are written.

    Yields
    ------
    dict[Path, tuple[str, bool]]
        Resolved paths mapped to SHA-256 digests and stress availability.
        Nested calls share the dictionary. The outermost call discards it
        on exit, including when an exception interrupts the operation.
    """
    current = _VERIFICATION_CACHE.get()
    if current is not None:
        yield current
        return
    cache: dict[Path, tuple[str, bool]] = {}
    token = _VERIFICATION_CACHE.set(cache)
    try:
        yield cache
    finally:
        _VERIFICATION_CACHE.reset(token)


def file_sha256(path: str | Path) -> str:
    """Hash the complete bytes of a file.

    Parameters
    ----------
    path : str or Path
        File to read; relative paths use the current working directory.

    Returns
    -------
    str
        Lowercase SHA-256 digest. Each call reads the file again, even
        when its modification time and size have not changed.

    Raises
    ------
    OSError
        If the file cannot be read.
    """
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_verified(source: Path, destination: Path, expected: str) -> None:
    """Copy input bytes and check the bytes actually written.

    Parameters
    ----------
    source : Path
        Original input, resolved by the caller.
    destination : Path
        New copied input. Parent directories are created automatically.
    expected : str
        SHA-256 recorded when the scientific bundle was created.

    Raises
    ------
    FileExistsError
        If ``destination`` already exists.
    ValueError
        If the copied bytes differ; the incomplete destination is
        removed.
    OSError
        If reading or writing fails. The original is never modified.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    created = False
    try:
        with source.open("rb") as incoming, destination.open("xb") as outgoing:
            created = True
            while block := incoming.read(1024 * 1024):
                digest.update(block)
                outgoing.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"Input changed after its identity was recorded: {source}"
            )
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
