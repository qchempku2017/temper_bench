"""Persistent file descriptions and locally loaded MLFF experiment results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from temper.schemas.base import DomainName, MSONableModel
from temper.schemas.mlff_train_bundle import MLFFTrainBundle
from temper.utils.file_paths import validate_submit_relative_path

if TYPE_CHECKING:
    from ase import Atoms
    import numpy as np
    from numpy.typing import NDArray

Checksum = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ExperimentStatus = Literal["prepared", "running", "completed", "failed"]
TrainingStatus = Literal[
    "pending", "running", "completed", "failed", "unavailable", "not_applicable"
]


class MLFFEvaluationManifest(MSONableModel):
    """Describe one planned test and record its results after evaluation.

    A pending record supplies the dataset path and checksum, requested
    properties, units, and prediction output path. Evaluation uses these
    fields directly, then fills the prediction checksum, duration and status.
    Calculator settings and model selection come from the experiment's bundle
    and are shared by all its tests. No numerical arrays are stored here.

    Parameters
    ----------
    **data : object
        Values for the fields below. No scientific files are opened.

    Attributes
    ----------
    dataset_role : {'train', 'test'}
        Whether this file contains fitted frames or held-out evaluation frames.
    source_group_name : str
        Group that supplied this dataset, including the other group in a cross-test.
    dataset_id : str
        Original exported filename identifying the dataset within its role.
    source_filename, source_domain : str
        Unchanged exported filename and original domain. Named datasets remain
        separate even when their bytes are identical.
    status : {'pending', 'completed', 'failed'}
        Evaluation state, initially pending.
    execution_input_path : str
        Copied test input relative to the bundle directory, used for local
        or remote execution. Local analysis instead reads the
        original file at bundle.training_unit.root_path/source_domain/source_filename.
        Cleanup may remove this temporary input after execution or upload.
    prediction_path : str
        NPZ file relative to results.json, containing numerical arrays only.
        This is a planned output location; the file need not exist while
        the test is pending or failed.
    reference_sha256 : str
        Expected reference-file checksum.
    prediction_sha256 : str or None
        Expected NPZ checksum; absent until evaluation completes.
    requested_properties : tuple of {'energy', 'forces', 'stress'}
        Physical properties requested for this dataset, in configuration order.
        Energy and forces are always requested; stress is optional.
    units : dict[str, str or None]
        Units of the prediction arrays: energy in eV, forces in eV/Angstrom,
        and stress in eV/Angstrom^3. The stress unit is None when not requested.
    wall_time_seconds : float or None
        Elapsed evaluation time, from reading the dataset through computing
        predictions and assembling arrays. Excludes NPZ writing and calculator
        construction. None means no duration was recorded. Use status to
        determine whether evaluation completed.
    """

    model_config = ConfigDict(extra="forbid")
    dataset_role: Literal["train", "test"]
    # Even though MLFFExperimentResult's bundle.training_unit already contains the group name,
    #   we still need to store it here for quick access,
    #   and avoid having to infer it from the dataset_id, source_filename,
    #   or index in evaluation_manifests.
    source_group_name: str = Field(min_length=1)
    dataset_id: str
    source_filename: str
    source_domain: DomainName
    status: Literal["pending", "completed", "failed"] = "pending"
    execution_input_path: str
    prediction_path: str
    reference_sha256: Checksum
    prediction_sha256: Checksum | None = None
    requested_properties: tuple[Literal["energy", "forces", "stress"], ...]
    units: dict[str, str | None]
    wall_time_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("execution_input_path", "prediction_path")
    @classmethod
    def _relative_path(cls, value: str) -> str:
        """Require a portable submit-relative path for evaluation inputs and outputs.

        Parameters
        ----------
        value : str
            Candidate relative POSIX path inside the bundle directory.

        Returns
        -------
        str
            Validated relative path unchanged.

        Raises
        ------
        TypeError
            If ``value`` is not a string.
        ValueError
            If ``value`` is empty, absolute, drive-qualified, uses backslashes,
            or contains traversal or unnormalized segments.
        """
        validate_submit_relative_path(value, label="result file")
        return value

    @model_validator(mode="after")
    def _check_completed(self) -> Self:
        """Ensure checksum and duration presence match evaluation status.

        Returns
        -------
        Self
            This validated evaluation manifest.

        Raises
        ------
        ValueError
            If ``status == "completed"`` while ``prediction_sha256`` is
            ``None``, if ``status != "completed"`` while
            ``prediction_sha256`` is populated, or if
            ``status == "pending"`` while ``wall_time_seconds`` is
            populated.
        """
        if self.status == "completed":
            if self.prediction_sha256 is None:
                raise ValueError(
                    "Completed tests require a prediction checksum."
                )
        else:
            if self.prediction_sha256 is not None:
                raise ValueError(
                    "Unfinished tests must not record a prediction checksum."
                )
            if self.status == "pending" and self.wall_time_seconds is not None:
                raise ValueError(
                    "Pending tests must not record wall_time_seconds."
                )
        return self


class MLFFExperimentManifest(MSONableModel):
    """Persist file references and training measurements in results.json.

    This stores the metadata needed to assemble an MLFFExperimentResult from
    downloaded predictions and the user's original local split datasets.
    The runner writes this model. Scientific data are assembled locally only
    when load_results is called.

    Parameters
    ----------
    **data : object
        Values for the fields below, validated without reading scientific files.

    Attributes
    ----------
    schema_version : {1}
        Saved manifest format version.
    status : {'prepared', 'running', 'completed', 'failed'}
        Execution state, initially prepared.
    bundle_path, bundle_sha256 : str
        Experiment settings file relative to results.json and its checksum.
        New runs reference bundle.json instead of embedding its contents.
    attempt_name : str or None
        Optional attempt label supplied by the writer. None means no label
        was recorded; collection does not fill or change this field.
    training_status : TrainingStatus
        pending, running, completed, failed, unavailable or not_applicable.
        Default unavailable means no measurement; not_applicable means zero-shot.
    training_wall_time_seconds : float or None
        Successful adapter.train() duration in seconds. Separate preparation,
        evaluation and transfers are excluded. None means no completed
        measurement; a later evaluation failure does not erase this value.
    evaluation_manifests : tuple[MLFFEvaluationManifest, ...]
        Held-out files in test-set order, then the complete training file for
        fine-tuning. These instructions include
        unfinished tests. The runner writes pending entries before execution
        and updates them after each test without a separate test-config file.
    package_versions : dict[str, str or None]
        Versions observed in the evaluation process, recorded once for all
        tests. Empty before evaluation; a None value means that package's
        installed version could not be found.

    Notes
    -----
    Inherited from_json_file and to_json_file read and write field dictionaries
    through from_dict and to_dict. Monty's as_dict and to_json are also available.
    File locations are not remembered; load_results requires an explicit
    base_dir for resolving file references. The manifest itself is not checksummed.
    """

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    status: ExperimentStatus = "prepared"
    bundle_path: str = "bundle.json"
    bundle_sha256: Checksum
    attempt_name: str | None = None
    training_status: TrainingStatus = "unavailable"
    training_wall_time_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    evaluation_manifests: tuple[MLFFEvaluationManifest, ...]
    package_versions: dict[str, str | None] = Field(default_factory=dict)

    @field_validator("bundle_path")
    @classmethod
    def _bundle_relative(cls, value: str) -> str:
        """Require a portable submit-relative path for the referenced bundle file.

        Parameters
        ----------
        value : str
            Candidate relative POSIX path to ``bundle.json``.

        Returns
        -------
        str
            Validated relative path unchanged.

        Raises
        ------
        TypeError
            If ``value`` is not a string.
        ValueError
            If ``value`` is empty, absolute, drive-qualified, uses backslashes,
            or contains traversal or unnormalized segments.
        """
        validate_submit_relative_path(value, label="bundle file")
        return value

    @model_validator(mode="after")
    def _check_state(self) -> Self:
        """Validate training duration, unique test keys, and completion status.

        Returns
        -------
        Self
            This validated experiment manifest.

        Raises
        ------
        ValueError
            If ``training_wall_time_seconds`` is inconsistent with
            ``training_status``, if ``evaluation_manifests`` is empty or
            contains duplicate ``(dataset_role, dataset_id)`` pairs, or if
            ``status == "completed"`` while training did not succeed or any
            evaluation manifest is not completed.
        """
        if (self.training_status == "completed") != (self.training_wall_time_seconds is not None):
            raise ValueError("Only completed training has a duration.")
        keys = [(entry.dataset_role, entry.dataset_id) for entry in self.evaluation_manifests]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Test dataset keys must be nonempty and unique.")
        if self.status == "completed":
            if self.training_status in {"pending", "running", "failed"}:
                raise ValueError(
                    "Completed manifest cannot have training_status="
                    f"{self.training_status!r}."
                )
            if any(
                entry.status != "completed"
                for entry in self.evaluation_manifests
            ):
                raise ValueError("Completed manifest contains unfinished tests.")
        return self

    def load_results(
        self, *,
        base_dir: str | Path, require_finite: bool = True,
    ) -> MLFFExperimentResult:
        """Check the original split and load each completed evaluation.

        Parameters
        ----------
        base_dir : str or Path
            Directory containing the manifest's referenced experiment settings
            and predictions. Pass the parent of results.json. Expands ~ and
            resolves relative paths against the current working directory.
            Keep the original training, validation and test datasets at
            the root recorded in bundle.training_unit. All must match
            their recorded checksums, even when only some predictions
            are available.
        require_finite : bool, default True
            Reject NaN and infinity in predictions and reference labels.

        Returns
        -------
        MLFFExperimentResult
            Newly loaded settings, training measurements and all completed test
            data in manifest order. Pending and failed tests have no loaded
            result; their status remains available in this manifest.
            No structures or arrays are cached in this manifest.
            Uses this object's fields without rereading the manifest file.

        Raises
        ------
        ValueError
            If a completed test's original dataset is missing,
            or referenced file checksums and data disagree.
        OSError
            If a required file cannot be read.
        """
        from temper.results_loading.result_loading import (
            load_results_from_manifest,
        )

        return load_results_from_manifest(
            self, require_finite=require_finite, base_dir=base_dir,
        )


@dataclass(frozen=True)
class MLFFEvaluationResult:
    """Hold the checked numerical data for one completed test.

    Not persistent. Loaded from an MLFFExperimentManifest upon request and
    discarded after use.

    Parameters
    ----------
    manifest : MLFFEvaluationManifest
        Original names, relative file locations, checksums, properties, units
        and measured evaluation duration. No numerical arrays are stored here.
    frames : tuple[ase.Atoms, ...]
        Reference structures with saved labels, without an MLFF calculator.
    predictions, references : dict[str, numpy.ndarray]
        Energies (n_frames,), forces (total_atoms, 3), and optional stresses
        (n_frames, 3, 3), in eV, eV/Angstrom and eV/Angstrom^3 respectively.
    atom_offsets, frame_indices : numpy.ndarray
        Integer force boundaries and zero-based exported frame indices.

    Attributes
    ----------
    manifest : MLFFEvaluationManifest
        The corresponding manifest used to build this result, including the
        test dataset domain, filename, checksums, units and evaluation duration,
        kept separately from the loaded scientific values.
    frames : tuple[ase.Atoms, ...]
        Structures in exported order.
    predictions, references : dict[str, numpy.ndarray]
        Aligned floating-point physical values. Arrays remain mutable.
    atom_offsets, frame_indices : numpy.ndarray
        Integer array boundaries and exported frame order.
    """

    manifest: MLFFEvaluationManifest
    frames: tuple[Atoms, ...]
    predictions: dict[str, NDArray[np.float64]]
    references: dict[str, NDArray[np.float64]]
    atom_offsets: NDArray[np.int64]
    frame_indices: NDArray[np.int64]


@dataclass(frozen=True)
class MLFFExperimentResult:
    """Hold one experiment's locally assembled settings and scientific results.

    Not persistent. Loaded from an MLFFExperimentManifest upon request and
    discarded after use.

    Parameters
    ----------
    manifest : MLFFExperimentManifest
        Runner record containing execution status, timings and checksums.
    bundle : MLFFTrainBundle
        Settings used to train or evaluate this model.
    evaluation_results : tuple[MLFFEvaluationResult, ...]
        Completed evaluations in manifest order.

    Attributes
    ----------
    manifest : MLFFExperimentManifest
        Recorded provenance and timing for this attempt.
    bundle : MLFFTrainBundle
        Packaged settings referenced by the manifest.
    evaluation_results : tuple[MLFFEvaluationResult, ...]
        Aligned predictions and labels for each completed evaluation.
    """

    manifest: MLFFExperimentManifest
    bundle: MLFFTrainBundle
    evaluation_results: tuple[MLFFEvaluationResult, ...]
