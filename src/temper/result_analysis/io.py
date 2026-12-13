"""Read and write typed benchmark records in a JSON Lines snapshot."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from temper.schemas.metrics import ExperimentMetrics
from temper.utils.file_writing import atomic_text_writer


def write_metrics(
    records: Iterable[ExperimentMetrics], output: str | Path
) -> int:
    """Write a sequence of calculated experiments to one atomic JSONL snapshot.

    Parameters
    ----------
    records : Iterable[ExperimentMetrics]
        Completed measurements in the desired output order, consumed once.
    output : str or Path
        Destination .jsonl file. Expands ~ and resolves from the working
        directory. Missing parent directories are created.

    Returns
    -------
    int
        Number of records written. An empty iterable produces an empty file.

    Raises
    ------
    ValueError
        If the output extension is invalid or record generation fails.
    OSError
        If the snapshot cannot be written. An error while consuming or writing
        records leaves an existing snapshot intact.
    """
    path = Path(output).expanduser().resolve()
    if path.suffix.lower() != ".jsonl":
        raise ValueError("The metrics output must have a .jsonl extension.")
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text_writer(path) as stream:
        for record in records:
            stream.write(record.model_dump_json(exclude_none=True) + "\n")
            count += 1
    return count


def read_metrics(path: str | Path) -> Iterator[ExperimentMetrics]:
    """Read typed experiment records one line at a time.

    Parameters
    ----------
    path : str or Path
        UTF-8 JSONL snapshot, relative to the working directory unless
        absolute.

    Yields
    ------
    ExperimentMetrics
        One bundle's results, indexed by metric name.

    Raises
    ------
    ValueError
        If any line is blank, malformed or incompatible.
    OSError
        If the file cannot be read.
    """
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        for line in stream:
            yield ExperimentMetrics.model_validate_json(line)
