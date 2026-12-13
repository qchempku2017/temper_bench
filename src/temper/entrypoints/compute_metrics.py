"""Command-line options for computing a local benchmark snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from temper.result_analysis.compute import iter_bundle_metrics
from temper.result_analysis.io import write_metrics
from temper.utils.defaults import (
    DEFAULT_BUNDLE_WRITE_ROOT,
    DEFAULT_MINIMUM_VACUUM_ANGSTROM,
    DEFAULT_PLANE_CUTOFF_ANGSTROM,
)

__all__ = [
    "add_compute_metrics_parser",
    "compute_metrics_cli",
]


def add_compute_metrics_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``compute_metrics`` command without opening datasets
    or importing backends.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Top-level CLI subcommand collection. Relative paths supplied to
        the registered options resolve from the working directory when
        the command runs.
    """
    parser = subparsers.add_parser(
        "compute_metrics",
        help="Compute metrics for each bundle's latest successful attempt.",
        description=(
            "Scan <bundle-root>/<model>/<domain>/bundle__* directories, load"
            " each bundle's highest-numbered verified completed attempt,"
            " compute all required benchmark metrics, and atomically write"
            " the results to a JSON Lines snapshot."
        ),
    )
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=Path(DEFAULT_BUNDLE_WRITE_ROOT),
        help=(
            "Root containing model/domain/bundle directories "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .jsonl output, atomically written.",
    )
    parser.add_argument(
        "--cutoff-angstrom",
        type=float,
        default=DEFAULT_PLANE_CUTOFF_ANGSTROM,
        help=(
            "Inclusive near-plane distance in angstroms "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--minimum-vacuum-angstrom",
        type=float,
        default=DEFAULT_MINIMUM_VACUUM_ANGSTROM,
        help=(
            "Minimum empty gap for slab detection in angstroms "
            "(default: %(default)s)."
        ),
    )


def compute_metrics_cli(
    bundle_root: str | Path,
    output: str | Path,
    *,
    cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM,
    minimum_vacuum_angstrom: float = DEFAULT_MINIMUM_VACUUM_ANGSTROM,
) -> int:
    """Compute metrics for all eligible bundles under ``bundle_root`` and
    atomically write the JSONL snapshot to ``output``.

    Parameters
    ----------
    bundle_root : str or Path
        Root directory containing ``<model>/<domain>/bundle__<uuid>`` folders.
    output : str or Path
        Destination ``.jsonl`` file path.
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive near-plane distance in angstroms for
        regional force metrics.
    minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
        Positive finite minimum vacuum gap in angstroms for slab detection.

    Returns
    -------
    int
        Number of bundle metric records written to ``output``.

    Raises
    ------
    ValueError
        If ``cutoff_angstrom`` or ``minimum_vacuum_angstrom`` is not positive
        and finite, ``output`` does not end with ``.jsonl``, a bundle escapes
        ``bundle_root``, duplicate bundle identities exist, or validation or
        metric computation fails.
    NotADirectoryError
        If ``bundle_root`` is not an existing directory.
    OSError
        If ``bundle_root``, result files, or ``output`` cannot be accessed
        or written.
    """
    records = iter_bundle_metrics(
        bundle_root,
        cutoff_angstrom=cutoff_angstrom,
        minimum_vacuum_angstrom=minimum_vacuum_angstrom,
    )
    return write_metrics(records, output)
