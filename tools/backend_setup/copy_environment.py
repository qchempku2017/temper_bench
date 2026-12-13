"""Copy a relocated environment onto storage with slow file operations.

Use this optional installation tool after unpacking a conda-pack archive on
local scratch. The archive must already have been created with --dest-prefix
set to the permanent destination. This tool copies files; it does not rewrite
embedded environment paths or validate GPU execution.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import os
from pathlib import Path
import shutil
import threading


def copy_environment(
    source: Path, destination: Path, workers: int = 16
) -> int:
    """Copy an environment into a new directory using concurrent file IO.

    Parameters
    ----------
    source : Path
        Unpacked environment directory. Relative paths resolve against
        the current working directory. Its contents must remain unchanged
        during copying. It is never deleted or modified.
    destination : Path
        New permanent directory, resolved against the working directory.
        It must not exist or be inside source. Embedded paths must already
        refer to this destination, for example through conda-pack's
        --dest-prefix option before unpacking the source tree.
    workers : int, default 16
        Number of concurrent file operations, between 1 and 64. Reduce this
        on sites with stricter filesystem concurrency limits.

    Returns
    -------
    int
        Number of regular files and symbolic links copied. Empty directories
        are also copied. Permissions and timestamps are preserved. Symbolic
        links retain their target text; hard links become independent files.

    Raises
    ------
    ValueError
        If workers is outside the accepted range or destination is inside
        source.
    FileExistsError
        If destination already exists; existing installations are never
        merged or overwritten.
    NotADirectoryError
        If source exists but is not a directory.
    OSError
        If source cannot be traversed or a copy fails. A partial destination
        remains for diagnosis and must not be activated as a complete
        environment. No installation checks are suppressed.
    """
    source = source.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination = destination.resolve()
    if not 1 <= workers <= 64 or destination.is_relative_to(source):
        raise ValueError("Use 1–64 workers and a destination outside source.")
    if not source.is_dir():
        raise NotADirectoryError(source)
    destination.mkdir(parents=True, exist_ok=False)
    directories = [source]
    entries: list[Path] = []

    def traversal_error(error: OSError) -> None:
        """Re-raise any directory traversal error encountered by ``os.walk``.

        Parameters
        ----------
        error : OSError
            Operating-system error raised while reading a source directory.

        Raises
        ------
        OSError
            Always re-raises ``error`` so partial or unreadable source trees
            are never silently skipped.
        """
        raise error

    for parent, names, files in os.walk(
        source, followlinks=False, onerror=traversal_error
    ):
        parent_path = Path(parent)
        for name in list(names):
            path = parent_path / name
            if path.is_symlink():
                entries.append(path)
                names.remove(name)
            else:
                directories.append(path)
        entries.extend(parent_path / name for name in files)

    def make_directory(path: Path) -> None:
        """Create the corresponding destination directory for a source directory.

        Parameters
        ----------
        path : Path
            Directory inside ``source`` whose relative path is created under
            ``destination``.

        Raises
        ------
        OSError
            If the destination directory cannot be created.
        """
        (destination / path.relative_to(source)).mkdir(
            parents=True, exist_ok=True
        )

    def copy_entry(path: Path) -> None:
        """Copy a single file or symbolic link into ``destination`` without following symlinks.

        Parameters
        ----------
        path : Path
            Regular file or symbolic link inside ``source``.

        Raises
        ------
        OSError
            If copying the file or recreating the symbolic link fails.
        """
        shutil.copy2(
            path, destination / path.relative_to(source), follow_symlinks=False
        )

    def copy_directory_metadata(path: Path) -> None:
        """Copy permissions and timestamps from a source directory to its destination counterpart.

        Parameters
        ----------
        path : Path
            Directory inside ``source``.

        Raises
        ------
        OSError
            If directory status metadata cannot be applied.
        """
        shutil.copystat(path, destination / path.relative_to(source))

    def run_batch(
        executor: ThreadPoolExecutor,
        operation: Callable[[Path], None],
        items: list[Path],
        *,
        report_progress: bool = False,
    ) -> None:
        """Execute ``operation`` over ``items`` and fail fast on the first error.

        Parameters
        ----------
        executor : ThreadPoolExecutor
            Active thread pool used to submit work items.
        operation : Callable[[Path], None]
            Per-path worker function.
        items : list[Path]
            Source paths to process concurrently.
        report_progress : bool, default False
            Whether to print progress every 1000 completed items.

        Raises
        ------
        BaseException
            Re-raises the first worker exception so callers can cancel
            queued futures immediately.
        """
        failed = threading.Event()

        def guarded(item: Path) -> None:
            """Run ``operation`` unless another worker has already failed.

            Parameters
            ----------
            item : Path
                Source path passed to ``operation``.

            Raises
            ------
            BaseException
                Re-raises any error from ``operation`` after signaling other
                workers to stop.
            """
            if failed.is_set():
                return
            try:
                operation(item)
            except BaseException:
                failed.set()
                raise

        pending = set()
        for item in items:
            if failed.is_set():
                break
            pending.add(executor.submit(guarded, item))
        completed = 0
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_EXCEPTION)
                for future in done:
                    future.result()
                    completed += 1
                    if report_progress and completed % 1000 == 0:
                        print(
                            f"Copied {completed}/{len(items)} files and links",
                            flush=True,
                        )
        except BaseException:
            failed.set()
            for future in pending:
                future.cancel()
            raise

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        run_batch(executor, make_directory, directories)
        run_batch(executor, copy_entry, entries, report_progress=True)
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    # Apply directory permissions and timestamps bottom-up after all children
    # are written so read-only directories never block updates to descendants.
    for directory in reversed(directories):
        copy_directory_metadata(directory)
    return len(entries)


def main() -> None:
    """Copy command-line source and destination paths, reporting completion.

    Accept SOURCE DESTINATION and optional --workers. Copy errors propagate
    with a nonzero exit status; see copy_environment for failure semantics.

    Raises
    ------
    OSError
        If source cannot be read, destination exists, or copying fails.
    ValueError
        If concurrency or destination placement is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()
    count = copy_environment(
        arguments.source, arguments.destination, arguments.workers
    )
    print(f"Completed {count} files and links")


if __name__ == "__main__":
    main()
