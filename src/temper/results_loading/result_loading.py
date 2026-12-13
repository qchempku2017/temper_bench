"""Load local scientific data described by a persistent result manifest."""

from __future__ import annotations

from pathlib import Path

from ase.io import read
import numpy as np
from numpy.typing import NDArray

from temper.results_loading.manifest_io import load_bundle_from_manifest
from temper.schemas.mlff_experiment_result import (
    MLFFEvaluationManifest,
    MLFFEvaluationResult,
    MLFFExperimentManifest,
    MLFFExperimentResult,
)
from temper.utils.file_hashing import file_sha256
from temper.utils.file_paths import (
    normalize_long_path,
    resolve_path_in_bundle,
)


def load_results_from_manifest(
    manifest: MLFFExperimentManifest,
    *,
    base_dir: str | Path,
    require_finite: bool = True,
) -> MLFFExperimentResult:
    """Verify the original split and load the completed evaluations.

    Parameters
    ----------
    manifest : MLFFExperimentManifest
        Persistent file descriptions and recorded training measurements.
        Uses the supplied object's fields; the manifest file is not reread.
    base_dir : str or Path
        Directory containing the manifest's referenced experiment settings and
        predictions. Pass the parent of results.json. Expands ~ and resolves
        relative paths against the current working directory. Reference labels
        are read from the original split directory recorded in the bundle.
        Keep all exported files there unchanged. Validation files are checked
        even though the model produces no evaluation arrays for them.
    require_finite : bool, default True
        Reject NaN and infinity in predictions and labels.

    Returns
    -------
    MLFFExperimentResult
        The supplied manifest, its referenced bundle and aligned scientific
        data. Each test exposes its description and units through its
        manifest; NPZ files supply only numerical arrays. All completed
        evaluation_results are loaded in manifest order. Pending and failed
        evaluation_results remain described in the manifest but have no loaded
        result.

    Raises
    ------
    ValueError
        If an original split file is missing, a referenced file has
        changed, or labels, units, shapes and frame order disagree.
    OSError
        If a required file cannot be read.
    """
    root = normalize_long_path(base_dir)
    bundle = load_bundle_from_manifest(manifest, root)
    unit = bundle.training_unit
    references: dict[str, Path] = {}
    for name, expected in unit.dataset_sha256.items():
        path = unit.resolve_local_dataset_path(name)
        if file_sha256(path) != expected:
            raise ValueError(f"Reference dataset checksum differs: {path}")
        references[name] = path
    evaluation_results = tuple(
        _load_evaluation_result_from_manifest(
            references[entry.source_filename],
            unit.has_stress(entry.source_filename),
            entry,
            root=root,
            require_finite=require_finite,
        )
        for entry in manifest.evaluation_manifests
        if entry.status == "completed"
    )
    return MLFFExperimentResult(
        manifest=manifest,
        bundle=bundle,
        evaluation_results=evaluation_results,
    )


def _verify_prediction_file(
    manifest: MLFFEvaluationManifest, root: Path
) -> Path:
    """Check a prediction file's checksum and return its resolved path.

    Parameters
    ----------
    manifest : MLFFEvaluationManifest
        Test metadata containing a bundle-relative prediction_path and a
        prediction_sha256 recorded after evaluation. A missing checksum
        prevents verification.
    root : pathlib.Path
        Directory containing the prediction outputs, normally the parent of
        results.json. Relative roots use the current working directory.

    Returns
    -------
    pathlib.Path
        Absolute prediction-file path, confined to root after resolving
        symbolic links, whose bytes match the recorded SHA-256 checksum.
        This reads the file for hashing but does not load or validate its
        numerical arrays. No files or manifest fields are modified.

    Raises
    ------
    ValueError
        If the checksum is absent, the path is invalid or escapes root,
        or the file bytes differ from the recorded checksum.
    OSError
        If the prediction file cannot be read or its path cannot be resolved.
    """
    if manifest.prediction_sha256 is None:
        raise ValueError("Missing prediction checksum.")
    prediction_path = resolve_path_in_bundle(root, manifest.prediction_path)
    if file_sha256(prediction_path) != manifest.prediction_sha256:
        raise ValueError("Retained prediction changed.")
    return prediction_path


def _load_evaluation_result_from_manifest(
    reference: Path,
    has_stress: bool,
    manifest: MLFFEvaluationManifest,
    *,
    root: Path,
    require_finite: bool,
) -> MLFFEvaluationResult:
    """Load one test's predictions and original labels, checking alignment.

    Parameters
    ----------
    reference : pathlib.Path
        Original split file whose checksum has already been checked.
    has_stress : bool
        Whether the original file contains stress labels for every frame.
    manifest : MLFFEvaluationManifest
        Completed test supplied by load_results_from_manifest, with reference
        and prediction checksums, requested properties, units, and the
        prediction-file path.
        The manifest role selects the original training file or one of the
        bundle's ordered test files.
    root : pathlib.Path
        Directory containing the prediction outputs, normally the parent of
        results.json. load_results_from_manifest supplies an absolute root;
        a relative root is interpreted against the current working directory.
    require_finite : bool
        If True, reject NaN and infinity in predictions and reference labels.
        False allows these values for inspection while retaining all checksum,
        property, unit, shape, and frame-alignment checks.

    Returns
    -------
    MLFFEvaluationResult
        Original ASE structures and aligned prediction and reference arrays:
        energies (n_frames,) in eV, forces (total_atoms, 3) in eV/Angstrom,
        and, when requested, stresses (n_frames, 3, 3) in eV/Angstrom^3.
        Atom offsets delimit each frame's forces, and frame indices preserve
        original dataset order. The result retains the supplied test manifest.
        No files or input objects are modified, and loaded data are not
        cached.

    Raises
    ------
    ValueError
        If original data are missing or empty, a checksum differs, required
        labels are unavailable, properties or units disagree with the bundle,
        or NPZ array names, shapes, numeric types or frame alignment are
        invalid. Also raised for nonfinite values when require_finite is True.
    OSError
        If a dataset or prediction file cannot be read.

    Notes
    -----
    NPZ files are opened with allow_pickle=False. Checksums establish which
    bytes were used; alignment checks establish how predictions correspond to
    reference frames and atoms, without assessing their physical accuracy.
    """
    properties = ["energy", "forces"] + (["stress"] if has_stress else [])
    units = {
        "energy": "eV",
        "forces": "eV/Angstrom",
        "stress": "eV/Angstrom^3" if "stress" in properties else None,
    }
    if (
        manifest.requested_properties != tuple(properties)
        or manifest.units != units
    ):
        raise ValueError(
            "Prediction properties or units do not match the bundle."
        )
    frames = tuple(read(reference, index=":"))
    counts = np.asarray([len(atoms) for atoms in frames], dtype=np.int64)
    if not frames or np.any(counts <= 0):
        raise ValueError("Test data must contain nonempty structures.")
    offsets = np.concatenate(
        (np.array([0], dtype=np.int64), np.cumsum(counts))
    )
    array_path = _verify_prediction_file(manifest, root)
    keys = {"energies", "forces", "atom_offsets", "frame_indices"}
    if "stress" in properties:
        keys.add("stresses")
    with np.load(array_path, allow_pickle=False) as saved:
        if set(saved.files) != keys:
            raise ValueError("Unexpected or missing prediction arrays.")
        arrays = {key: saved[key] for key in keys}
    for key, expected in (
        ("atom_offsets", offsets),
        ("frame_indices", np.arange(len(frames))),
    ):
        if arrays[key].dtype.kind not in "iu" or not np.array_equal(
            arrays[key], expected
        ):
            raise ValueError(f"Invalid prediction {key} alignment.")
    shapes: dict[str, tuple[int, ...]] = {
        "energies": (len(frames),),
        "forces": (int(offsets[-1]), 3),
    }
    if "stress" in properties:
        shapes["stresses"] = (len(frames), 3, 3)
    predictions: dict[str, NDArray[np.float64]] = {}
    for key, shape in shapes.items():
        if arrays[key].shape != shape or arrays[key].dtype.kind not in "fi":
            raise ValueError(f"Invalid prediction {key} shape or dtype.")
        predictions[key] = np.asarray(arrays[key], dtype=np.float64)
    try:
        references = {
            "energies": np.asarray(
                [frame.get_potential_energy() for frame in frames],
                dtype=np.float64,
            ),
            "forces": np.asarray(
                np.concatenate(
                    [
                        frame.get_forces(apply_constraint=False)
                        for frame in frames
                    ]
                ),
                dtype=np.float64,
            ),
        }
        if "stress" in properties:
            references["stresses"] = np.asarray(
                [
                    frame.get_stress(
                        voigt=False,
                        apply_constraint=False,
                        include_ideal_gas=False,
                    )
                    for frame in frames
                ],
                dtype=np.float64,
            )
    except Exception as error:
        raise ValueError(
            "Reference dataset lacks required physical labels."
        ) from error
    for key, values in references.items():
        if values.shape != shapes[key]:
            raise ValueError(f"Invalid reference {key} shape.")
    if require_finite and any(
        not np.isfinite(array).all()
        for array in (*predictions.values(), *references.values())
    ):
        raise ValueError("Predictions or labels contain NaN or infinity.")
    return MLFFEvaluationResult(
        manifest,
        frames,
        predictions,
        references,
        offsets,
        np.asarray(arrays["frame_indices"], dtype=np.int64),
    )
