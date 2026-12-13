"""Run ordered MLFF predictions through one locally selected ASE
Calculator."""

from __future__ import annotations

from temper import __version__
from temper.job_management.input_utils import verify_dataset_and_model_hashes
from temper.mlff.pipeline.calculators import build_calculator
from temper.results_loading.manifest_io import load_bundle_from_manifest
from temper.schemas.mlff_experiment_result import (
    MLFFEvaluationManifest,
    MLFFExperimentManifest,
)
from temper.utils.file_hashing import file_sha256
from temper.utils.file_paths import resolve_path_in_bundle

from collections.abc import Iterable
from importlib import metadata
import logging
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from ase.calculators.calculator import Calculator
from ase.io import iread

logger = logging.getLogger(__name__)


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Atomically write compressed NumPy prediction arrays to ``path``.

    Parameters
    ----------
    path : Path
        Destination ``.npz`` file path. Parent directories are created
        automatically.
    arrays : dict[str, np.ndarray]
        Mapping of array names (``"energies"``, ``"forces"``,
        ``"atom_offsets"``, ``"frame_indices"``, and optional
        ``"stresses"``) to numeric NumPy arrays.

    Raises
    ------
    OSError
        If the temporary archive cannot be written or replaced into
        ``path``. Any partial temporary file is removed before
        re-raising.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _installed_versions(
    package_names: Iterable[str],
) -> dict[str, str | None]:
    """Query installed Python distribution versions for provenance.

    Parameters
    ----------
    package_names : Iterable[str]
        Backend Python distribution names declared by the bundle's
        ``MLFFSpec.implementations``.

    Returns
    -------
    dict[str, str | None]
        Mapping of ``"temper-bench"``, each requested distribution in
        ``package_names``, ``"ase"``, and ``"numpy"`` to their installed
        version strings (or ``None`` for requested backend packages that
        are not found in distribution metadata).
    """
    versions: dict[str, str | None] = {"temper-bench": __version__}
    for name in package_names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    for name in ("ase", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _evaluate_dataset(
    *,
    bundle_root: Path,
    calculator: Calculator,
    manifest: MLFFEvaluationManifest,
) -> None:
    """Write predictions and fill one dataset's result fields after
    success.

    Parameters
    ----------
    bundle_root : Path
        Resolved directory containing ``bundle.json``, copied evaluation
        inputs, and prediction output locations.
    calculator : Calculator
        Initialized ASE calculator used to evaluate each frame.
    manifest : MLFFEvaluationManifest
        Entry for an input verified before evaluation started. On success,
        store the prediction checksum, duration in seconds and completion
        status in this entry.

    Raises
    ------
    ValueError
        If ``manifest.requested_properties`` lacks ``"energy"`` or
        ``"forces"``, or if an input or output path escapes ``bundle_root``.
    RuntimeError
        If the calculator fails or returns an invalid shape on any
        frame.
    OSError
        If the input dataset cannot be read or the compressed ``.npz``
        prediction file cannot be written.
    """
    logger.info("Evaluating dataset %s", manifest.dataset_id)
    properties = manifest.requested_properties
    if "energy" not in properties or "forces" not in properties:
        raise ValueError(
            f"Dataset {manifest.dataset_id} requires energy and forces."
        )
    source = resolve_path_in_bundle(bundle_root, manifest.execution_input_path)
    prediction_path = resolve_path_in_bundle(bundle_root, manifest.prediction_path)

    started = time.perf_counter()
    energies: list[float] = []
    forces: list[np.ndarray] = []
    stresses: list[np.ndarray] = []
    offsets: list[int] = [0]
    frame_indices: list[int] = []
    for frame_index, atoms in enumerate(iread(source, index=":")):
        atoms.calc = calculator
        try:
            energies.append(float(atoms.get_potential_energy()))
            frame_forces = np.asarray(
                atoms.get_forces(apply_constraint=False), dtype=np.float64
            )
            if frame_forces.shape != (len(atoms), 3):
                raise ValueError(
                    f"forces shape {frame_forces.shape} does not match"
                    f" ({len(atoms)}, 3)"
                )
            forces.append(frame_forces)
            if "stress" in properties:
                stress = np.asarray(
                    atoms.get_stress(
                        voigt=False,
                        apply_constraint=False,
                        include_ideal_gas=False,
                    ),
                    dtype=np.float64,
                )
                if stress.shape != (3, 3):
                    raise ValueError(
                        f"stress shape {stress.shape} does not match (3, 3)"
                    )
                stresses.append(stress)
        except Exception as error:
            raise RuntimeError(
                f"Evaluation failed for {manifest.dataset_id} frame {frame_index}:"
                f" {error}"
            ) from error
        offsets.append(offsets[-1] + len(atoms))
        frame_indices.append(frame_index)

    concatenated_forces = (
        np.concatenate(forces, axis=0)
        if forces
        else np.empty((0, 3), dtype=np.float64)
    )
    arrays = {
        "energies": np.asarray(energies, dtype=np.float64),
        "forces": concatenated_forces,
        "atom_offsets": np.asarray(offsets, dtype=np.int64),
        "frame_indices": np.asarray(frame_indices, dtype=np.int64),
    }
    if "stress" in properties:
        arrays["stresses"] = np.asarray(stresses, dtype=np.float64).reshape(
            (-1, 3, 3)
        )

    wall_time = time.perf_counter() - started
    _write_npz(prediction_path, arrays)
    logger.debug("Wrote predictions to %s", prediction_path)
    manifest.prediction_sha256 = file_sha256(prediction_path)
    manifest.wall_time_seconds = wall_time
    manifest.status = "completed"


def run_evaluation(
    manifest: MLFFExperimentManifest,
    *,
    bundle_root: str | Path,
) -> None:
    """Evaluate the manifest's datasets using its referenced bundle settings.

    Parameters
    ----------
    manifest : MLFFExperimentManifest
        Running experiment manifest created by the pipeline runner. This
        function updates its test entries and execution status in place and
        saves progress to bundle_root/results.json after each dataset. Training
        status and duration are preserved. Test descriptions, units and measured
        evaluation durations are stored here; installed package versions are
        recorded once for all tests. No manifest is loaded or created here.
        Once the input checks pass, a new run clears previous measurements.
        If prediction then fails, completed datasets from this run remain
        available. The referenced bundle supplies calculator settings,
        package versions and the pretrained or fine-tuned model location.
    bundle_root : str or pathlib.Path
        Directory containing the manifest's referenced bundle, model files,
        and prediction outputs. Expands ~ and resolves relative paths against
        the current working directory. Check all copied datasets, including
        validation, before loading the calculator or replacing earlier
        measurements. Original workstation paths are never used.

    Raises
    ------
    ValueError
        If a path is invalid, the bundle is unpackaged or its bytes have
        changed, reference bytes have changed, or test descriptions do
        not match the referenced bundle.
    RuntimeError
        If a Calculator fails on a requested dataset property.
    ImportError
        If the selected calculator backend is not installed.
    OSError
        If required input files cannot be read or predictions and manifest
        updates cannot be written.

    Notes
    -----
    Schema version 1 writes numerical arrays only to NPZ files and records
    their descriptions in the single root results.json.
    Exact exported filenames are preserved in test manifests;
    dataset identifiers are the original test filenames.
    Fine-tuning callers must finish training and prepare any required
    evaluation export first; run_pipeline performs both steps and cleans
    up the temporary export afterward.
    """
    bundle_root = Path(bundle_root).expanduser().resolve()
    bundle = load_bundle_from_manifest(manifest, bundle_root)
    files = bundle.files
    if files is None:
        raise ValueError(
            "Bundle has not been packaged; call write_submit_folder first."
        )
    verify_dataset_and_model_hashes(
        bundle, bundle_root, verify_model=bundle.unit_type == "zeroshot"
    )
    model_path = (
        files.evaluation_model or files.training_output_files["trained_model"]
        if bundle.unit_type == "finetune"
        else files.pretrained_model
    )
    calculator = build_calculator(
        identifier=bundle.mlff_spec.mlff_type,
        model=resolve_path_in_bundle(bundle_root, model_path),
        parameters=bundle.mlff_spec.testing_parameters,
    )
    manifest.package_versions = _installed_versions(
        item.name for item in bundle.mlff_spec.implementations
        if item.kind == "python_distribution"
    )
    manifest.status = "running"
    for test in manifest.evaluation_manifests:
        test.status = "pending"
        test.prediction_sha256 = None
        test.wall_time_seconds = None
    manifest.to_json_file(bundle_root / "results.json")
    for test in manifest.evaluation_manifests:
        try:
            _evaluate_dataset(
                bundle_root=bundle_root,
                calculator=calculator, manifest=test,
            )
        except BaseException:
            test.status = "failed"
            manifest.status = "failed"
            manifest.to_json_file(bundle_root / "results.json")
            raise
        # A write error must not relabel a completed prediction as failed.
        manifest.to_json_file(bundle_root / "results.json")
    manifest.status = "completed"
    manifest.to_json_file(bundle_root / "results.json")
