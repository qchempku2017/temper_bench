"""Instantiate registered calculations and analyze loaded experiments."""

from __future__ import annotations

from collections.abc import Iterator
import math
from pathlib import Path

from temper.result_analysis import errors, performance  # Register built-in metrics.
from temper.result_analysis.base import BaseMetric
from temper.results_loading.attempts import load_latest_successful_attempt
from temper.schemas.metrics import ExperimentMetrics, MetricResult
from temper.schemas.mlff_experiment_result import MLFFExperimentResult
from temper.utils.defaults import (
    DEFAULT_MINIMUM_VACUUM_ANGSTROM,
    DEFAULT_PLANE_CUTOFF_ANGSTROM,
)
from temper.utils.file_paths import normalize_long_path


def _validate_distance_options(
    cutoff_angstrom: float,
    minimum_vacuum_angstrom: float,
) -> None:
    """Validate positive finite regional geometry distance options.

    Parameters
    ----------
    cutoff_angstrom : float
        Candidate near-plane distance threshold in angstroms.
    minimum_vacuum_angstrom : float
        Candidate minimum qualifying vacuum gap in angstroms.

    Raises
    ------
    ValueError
        If either option is a boolean, non-numeric, non-finite, or not
        strictly positive.
    """
    for name, value in (
        ("cutoff_angstrom", cutoff_angstrom),
        ("minimum_vacuum_angstrom", minimum_vacuum_angstrom),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be positive and finite.")


def make_metric(
    name: str,
    *,
    cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM,
    minimum_vacuum_angstrom: float = DEFAULT_MINIMUM_VACUUM_ANGSTROM,
) -> BaseMetric:
    """Instantiate a registered benchmark metric by name.

    Parameters
    ----------
    name : str
        Registered metric name (for example, ``"energy_errors"``,
        ``"force_errors"``, ``"stress_errors"``,
        ``"surface_force_errors"``, ``"interface_force_errors"``,
        ``"training_time_per_atom"``, or ``"evaluation_time_per_atom"``).
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive near-plane distance threshold in angstroms
        passed to regional force metrics (default 3.0 Å). Ignored by
        non-regional metrics.
    minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
        Positive finite minimum qualifying vacuum gap in angstroms passed to
        ``surface_force_errors`` (default 6.0 Å). Ignored by other metrics.

    Returns
    -------
    BaseMetric
        Configured metric calculator ready to evaluate a loaded experiment.

    Raises
    ------
    ValueError
        If ``name`` is not registered in ``BaseMetric.registry`` or if a
        distance parameter used by the requested metric is non-positive or
        non-finite.
    """
    metric = BaseMetric.registry.get(name)
    if metric is None:
        raise ValueError(f"Unknown requested metric: {name!r}")
    return metric.from_options(
        cutoff_angstrom=cutoff_angstrom,
        minimum_vacuum_angstrom=minimum_vacuum_angstrom,
    )


def compute_metrics(
    experiment: MLFFExperimentResult,
    *,
    cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM,
    minimum_vacuum_angstrom: float = DEFAULT_MINIMUM_VACUUM_ANGSTROM,
) -> dict[str, tuple[MetricResult, ...]]:
    """Calculate all measurements requested by one completed experiment.

    Parameters
    ----------
    experiment : MLFFExperimentResult
        Loaded bundle experiment with verified predictions, reference labels,
        and timing manifests.
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive near-plane distance in angstroms for
        regional force errors (default 3.0 Å).
    minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
        Positive finite minimum qualifying vacuum gap in angstroms for slab
        surface detection (default 6.0 Å).

    Returns
    -------
    dict[str, tuple[MetricResult, ...]]
        Computed measurement tuples keyed by each metric name in
        ``experiment.bundle.training_unit.required_metric_names``, preserving
        evaluated dataset order.

    Raises
    ------
    ValueError
        If ``cutoff_angstrom`` or ``minimum_vacuum_angstrom`` is not positive
        and finite, ``experiment.manifest.status != "completed"``, any
        requested metric name is unknown, or any metric calculation fails.
    """
    _validate_distance_options(cutoff_angstrom, minimum_vacuum_angstrom)
    if experiment.manifest.status != "completed":
        raise ValueError("Benchmark metrics require a completed experiment.")
    return {
        name: make_metric(
            name,
            cutoff_angstrom=cutoff_angstrom,
            minimum_vacuum_angstrom=minimum_vacuum_angstrom,
        ).compute(experiment)
        for name in experiment.bundle.training_unit.required_metric_names
    }


def _iter_bundle_metrics(
    bundle_root: str | Path,
    *,
    cutoff_angstrom: float,
    minimum_vacuum_angstrom: float,
) -> Iterator[ExperimentMetrics]:
    """Yield computed metrics for each bundle with a verified completed attempt.

    Parameters
    ----------
    bundle_root : str or Path
        Root directory of the ``<model>/<domain>/bundle__<uuid>`` hierarchy.
    cutoff_angstrom : float
        Validated near-plane distance threshold in angstroms.
    minimum_vacuum_angstrom : float
        Validated minimum qualifying vacuum gap in angstroms.

    Yields
    ------
    ExperimentMetrics
        Computed metric snapshot for one bundle's latest successful attempt.

    Raises
    ------
    NotADirectoryError
        If ``bundle_root`` is not an existing directory.
    ValueError
        If a bundle directory escapes ``bundle_root``, duplicate bundle UUIDs
        exist, or validation/metric computation fails.
    OSError
        If ``bundle_root`` does not exist or a required result file cannot be
        read.
    """
    raw_root = Path(bundle_root).expanduser().resolve(strict=True)
    if not raw_root.is_dir():
        raise NotADirectoryError(raw_root)
    root = normalize_long_path(raw_root)
    seen: set[str] = set()
    for folder in sorted(root.glob("*/*/bundle__*")):
        if not folder.is_dir():
            continue
        if not normalize_long_path(folder.resolve()).is_relative_to(root):
            raise ValueError(
                f"Bundle directory escapes the supplied root: {folder}"
            )
        selected = load_latest_successful_attempt(folder)
        if selected is None:
            continue
        directory, manifest_sha256, experiment = selected
        identity = str(experiment.bundle.mlff_train_bundle_id)
        if identity in seen:
            raise ValueError(f"Duplicate bundle identity in {folder}")
        seen.add(identity)
        training_unit = experiment.bundle.training_unit
        try:
            measurements = compute_metrics(
                experiment,
                cutoff_angstrom=cutoff_angstrom,
                minimum_vacuum_angstrom=minimum_vacuum_angstrom,
            )
        except ValueError as error:
            raise ValueError(f"{directory}: {error}") from error
        yield ExperimentMetrics(
            bundle_id=experiment.bundle.mlff_train_bundle_id,
            domain=training_unit.domain,
            training_group=training_unit.group_name,
            attempt=normalize_long_path(directory)
            .relative_to(root)
            .as_posix(),
            manifest_sha256=manifest_sha256,
            metrics=measurements,
        )


def iter_bundle_metrics(
    bundle_root: str | Path,
    *,
    cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM,
    minimum_vacuum_angstrom: float = DEFAULT_MINIMUM_VACUUM_ANGSTROM,
) -> Iterator[ExperimentMetrics]:
    """Analyze the latest successful attempt of each bundle under a bundle root.

    Scans ``<bundle_root>/<model>/<domain>/bundle__*`` in sorted order,
    selects each bundle's highest-numbered successful attempt via
    ``load_latest_successful_attempt``, and computes all metrics listed in the
    bundle's ``training_unit.required_metric_names``. Bundles without any
    successful attempt are skipped.

    Parameters
    ----------
    bundle_root : str or Path
        Root directory of the ``<model>/<domain>/bundle__<uuid>`` hierarchy,
        resolved relative to the current working directory if not absolute.
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive near-plane distance in angstroms for
        regional force errors (default 3.0 Å).
    minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
        Positive finite minimum qualifying vacuum gap in angstroms for slab
        surface detection (default 6.0 Å).

    Yields
    ------
    ExperimentMetrics
        One record per bundle that has a valid completed attempt, recording
        its bundle ID, domain, training group, relative attempt directory,
        manifest SHA-256 digest, and computed metrics dictionary.

    Raises
    ------
    ValueError
        If ``cutoff_angstrom`` or ``minimum_vacuum_angstrom`` is not positive
        and finite, a bundle directory escapes ``bundle_root``, two bundle
        directories share the same bundle UUID, or a selected attempt fails
        validation or metric computation.
    OSError
        If ``bundle_root`` does not exist, is not a directory, or a required
        result file cannot be read.
    """
    _validate_distance_options(cutoff_angstrom, minimum_vacuum_angstrom)
    return _iter_bundle_metrics(
        bundle_root,
        cutoff_angstrom=cutoff_angstrom,
        minimum_vacuum_angstrom=minimum_vacuum_angstrom,
    )
