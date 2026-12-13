"""Load the most recent usable experiment in a single bundle directory."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from temper.job_management.download_utils import verified_manifest_checksum
from temper.schemas.mlff_experiment_result import (
    MLFFExperimentManifest,
    MLFFExperimentResult,
)
from temper.utils.file_hashing import file_sha256
from temper.utils.file_paths import normalize_long_path, resolve_path_in_bundle


def load_latest_successful_attempt(
    bundle_directory: str | Path,
) -> tuple[Path, str, MLFFExperimentResult] | None:
    """Load the highest-numbered successful attempt from a bundle directory.

    Inspects direct ``attempt_<N>`` subdirectories of ``bundle_directory`` in
    descending numeric order:

    - **Managed attempts** (those containing ``job.json``) must live under the
      three-level managed bundle hierarchy ``<root>/<model>/<domain>/<bundle>``
      so ``job.json``'s store-relative ``attempt_folder_name`` can be verified,
      must not be abandoned, must have ``computation_status == "completed"``
      and ``collection_status == "verified"``, and their ``results.json``
      SHA-256 digest must match the checksum recorded in ``job.json``.
      Non-completed or unverified managed attempts are skipped so an earlier
      verified attempt can be selected.
    - **Standalone attempts** (those without ``job.json``) must contain a
      ``results.json`` manifest with ``status == "completed"``. Attempts whose
      manifest has ``status`` in ``{"prepared", "running", "failed"}`` are
      skipped.

    Once an eligible attempt is selected, its manifest, predictions, and
    reference datasets are loaded and verified. Any corruption, checksum
    mismatch, or bundle identity mismatch in the selected attempt raises a
    ``ValueError`` rather than falling back to an older attempt.

    Parameters
    ----------
    bundle_directory : str or Path
        Local bundle directory whose name ends with ``__<bundle_uuid>``.
        Managed attempts (containing ``job.json``) require the three-level
        hierarchy ``<root>/<model>/<domain>/<bundle>``. Relative paths resolve
        from the current working directory.

    Returns
    -------
    tuple[Path, str, MLFFExperimentResult] or None
        Three-tuple ``(attempt_directory, manifest_sha256, experiment_result)``
        for the highest-numbered successful attempt, or ``None`` when the
        bundle has no completed standalone run or verified managed job.

    Raises
    ------
    NotADirectoryError
        If ``bundle_directory`` is not an existing directory.
    ValueError
        If ``bundle_directory`` does not end in ``__<UUID>``, an attempt path
        escapes ``bundle_directory``, or the selected attempt's files are
        corrupted or belong to a different bundle.
    OSError
        If a required file is missing or unreadable.
    """
    raw_folder = Path(bundle_directory).expanduser().resolve(strict=True)
    if not raw_folder.is_dir():
        raise NotADirectoryError(raw_folder)
    folder = normalize_long_path(raw_folder)
    if "__" not in folder.name:
        raise ValueError(
            f"Bundle directory name must end with '__<UUID>': {raw_folder}"
        )
    try:
        identity = UUID(folder.name.rsplit("__", 1)[-1])
    except ValueError as error:
        raise ValueError(
            f"Bundle directory name must end with '__<UUID>': {raw_folder}"
        ) from error
    attempts = (
        path
        for path in folder.glob("attempt_*")
        if path.is_dir()
        and path.name[8:].isascii()
        and path.name[8:].isdigit()
    )
    for attempt in sorted(
        attempts, key=lambda path: int(path.name[8:]), reverse=True
    ):
        if normalize_long_path(attempt.resolve()).parent != folder:
            raise ValueError(f"Attempt path escapes its bundle: {attempt}")
        expected = None
        if (attempt / "job.json").exists():
            expected = verified_manifest_checksum(attempt, identity)
            if expected is None:
                continue
        elif not (attempt / "results.json").exists():
            continue
        path = resolve_path_in_bundle(attempt, "results.json")
        digest = file_sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Collected results.json changed in {attempt}")
        fields = json.loads(path.read_bytes())
        if (
            expected is None
            and isinstance(fields, dict)
            and fields.get("status") in {"prepared", "running", "failed"}
        ):
            continue
        manifest = MLFFExperimentManifest.model_validate(fields)
        if manifest.status != "completed":
            raise ValueError(f"Incomplete selected experiment in {attempt}")
        result = manifest.load_results(base_dir=attempt)
        if result.bundle.mlff_train_bundle_id != identity:
            raise ValueError(f"Bundle identity mismatch in {attempt}")
        return attempt, digest, result
    return None


def load_latest_successful_result(
    bundle_directory: str | Path,
) -> MLFFExperimentResult | None:
    """Load the verified ``MLFFExperimentResult`` for a bundle's latest
    successful attempt.

    Parameters
    ----------
    bundle_directory : str or Path
        Local bundle directory whose name ends with ``__<bundle_uuid>``.
        Managed attempts (containing ``job.json``) require the three-level
        hierarchy ``<root>/<model>/<domain>/<bundle>``. Resolved from the
        current working directory if relative.

    Returns
    -------
    MLFFExperimentResult or None
        Verified experiment result for the highest-numbered successful
        attempt, or ``None`` when the bundle has no eligible attempt.

    Raises
    ------
    NotADirectoryError
        If ``bundle_directory`` is not an existing directory.
    ValueError
        If ``bundle_directory`` does not end with ``__<UUID>``, or if
        provenance, reference labels, predictions, or file checksums
        disagree in the selected attempt.
    OSError
        If a required file in the selected attempt cannot be read.
    """
    selected = load_latest_successful_attempt(bundle_directory)
    return None if selected is None else selected[2]
