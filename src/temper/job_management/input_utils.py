"""Mappings for temporary copied inputs and their recorded content
digests."""

from __future__ import annotations

from pathlib import Path
from temper.job_management.schemas.records import JobRecord
from temper.schemas.mlff_train_bundle import MLFFTrainBundle
from temper.utils.file_hashing import file_sha256
from temper.utils.file_paths import resolve_path_in_bundle


def load_bundle(
    record: JobRecord,
    root: Path,
    *,
    verify_files: bool = False,
    require_packaged: bool = False,
) -> MLFFTrainBundle:
    """Read the shared bundle from the bundle directory.

     Every bundle may have multiple attempts.
     Also checks whether this bundle belongs to this attempt corresponding to the provided
     record.

    Parameters
    ----------
    record : JobRecord
        Job record with a bundle path relative to the attempt directory.
    root : Path
        Attempt directory used to resolve the bundle path. The bundle
        must remain inside its parent bundle directory.
    verify_files : bool, default False
        Verify original dataset bytes when True, as required before
        resubmission. False allows inspection and collection when source
        datasets are absent.
    require_packaged : bool, default False
        Require the bundle's files field to contain packaged
        input/output locations. Use True for execution and result
        collection. These locations are relative to the attempt
        directory. False permits an unpackaged bundle, for example when
        inspecting its domain or preparing a retry. This check does not
        verify that the packaged files exist.

    Returns
    -------
    MLFFTrainBundle
        Shared bundle with its scientific identity checked against
        bundle_id. Its files field may be None unless require_packaged
        is True.

    Raises
    ------
    ValueError
        If the reference leaves the bundle directory, the bundle ID
        differs, the bundle or requested dataset verification is
        invalid, or packaged file locations are required but absent.
    OSError
        If the bundle or a dataset required for verification cannot be
        read.
    """
    context = {"verify_files": verify_files}
    relative = Path(record.relative_source_bundle_path)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(
        root.parent.resolve()
    ):
        raise ValueError(
            "Source bundle must be relative to the attempt and inside its"
            " bundle directory."
        )
    bundle = MLFFTrainBundle.from_json_file(path, context=context)
    if str(bundle.mlff_train_bundle_id) != record.bundle_id:
        raise ValueError(
            "Referenced bundle ID differs from the attempt's bundle ID."
        )
    if require_packaged and bundle.files is None:
        raise ValueError(
            "Attempt bundle is not packaged with input and output file"
            " specifications."
        )
    return bundle


def get_dataset_and_model_hashes(
    bundle: MLFFTrainBundle, *, include_model: bool = True,
) -> dict[str, str]:
    """Map packaged dataset and pretrained-model paths to recorded
    SHA-256 hashes.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Packaged bundle with checksums for all training, validation and test files.
    include_model : bool, default True
        Include pretrained weights for submission and training. When
        evaluating a fine-tuned model, only the split files are needed.

    Returns
    -------
    dict[str, str]
        Bundle-relative model and dataset paths mapped to SHA-256
        values. Configuration files and scripts are excluded; no files
        are read.

    Raises
    ------
    ValueError
        If the bundle has not been packaged.
    """
    files = bundle.files
    if files is None:
        raise ValueError("Bundle has not been packaged.")
    unit = bundle.training_unit
    result: dict[str, str] = {}
    if include_model:
        result[files.pretrained_model] = (
            bundle.mlff_spec.pretrained_model.artifacts["model"].sha256
        )
    for key, name in (("train", unit.train_set), ("validation", unit.val_set)):
        if name is not None:
            result[files.training_input_files[key]] = unit.dataset_sha256[name]
    for name in unit.test_sets:
        result[files.test_input_files[name]] = unit.dataset_sha256[name]
    return result


def verify_dataset_and_model_hashes(
    bundle: MLFFTrainBundle, root: Path, *, verify_model: bool = True,
) -> None:
    """Check copied inputs without opening paths on the original workstation.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Packaged bundle loaded with verify_files=False validation
        context.
    root : Path
        Directory containing bundle.json and the copied inputs. Relative
        paths start at the current working directory.
    verify_model : bool, default True
        Also check the original pretrained weights. After fine-tuning,
        evaluation uses the trained model and only needs the datasets.

    Raises
    ------
    ValueError
        If the bundle is unpackaged, a path leaves the bundle directory,
        or a copied file no longer matches its recorded checksum.
    OSError
        If a copied input cannot be read.
    """
    inputs = get_dataset_and_model_hashes(bundle, include_model=verify_model)
    for name, expected in inputs.items():
        if file_sha256(resolve_path_in_bundle(root, name)) != expected:
            raise ValueError(f"Packaged input changed: {name}")
