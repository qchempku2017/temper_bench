"""Atomic pairings of benchmark datasets and MLFF specifications."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import UUID

from pydantic import (
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
import temper

from temper.schemas.base import ManagedIdentityModel, MSONableModel
from temper.utils.file_paths import validate_submit_relative_path
from temper.schemas.mlff_spec import MLFFSpec
from temper.schemas.train_unit import TrainingUnit

_MLFF_TRAIN_BUNDLE_ID_NAMESPACE = UUID("cb75bc42-06f5-5eec-8d38-a711f707d4c2")


def _nested_identity(value: Any) -> str:
    """Reduce a nested persisted record to its managed identity.

    Parameters
    ----------
    value : Any
        Nested :class:`TrainingUnit`, :class:`MLFFSpec`, or identity value.

    Returns
    -------
    str
        Canonical string representation of the nested record's managed UUID.

    Raises
    ------
    ValueError
        If ``value`` is a :class:`TrainingUnit` or :class:`MLFFSpec` whose
        managed identity is ``None``.
    """
    if isinstance(value, TrainingUnit):
        if value.training_unit_id is None:
            raise ValueError(
                "Nested TrainingUnit identity has not been initialized."
            )
        return str(value.training_unit_id)
    if isinstance(value, MLFFSpec):
        if value.mlff_spec_id is None:
            raise ValueError(
                "Nested MLFFSpec identity has not been initialized."
            )
        return str(value.mlff_spec_id)
    return str(value)


class MLFFBundleFiles(MSONableModel):
    """Record where a packaged experiment reads and writes its files.

    Every path is relative to the directory containing bundle.json,
    including paths to directories. These are planned locations:
    packaging copies input datasets and pretrained weights. Runtime
    preparation writes native configs and scripts; execution creates
    converted datasets, resolved backend configs and results. A recorded
    output therefore need not exist yet.

    Parameters
    ----------
    **data : object
        Values for the attributes below. Paths are portable relative paths;
        constructing this record does not create any files.

    Attributes
    ----------
    pretrained_model : str
        Copied pretrained weights. Fine-tuning starts from this file;
        zero-shot evaluation uses it directly. Execution does not modify
        it.
    training_input_files : dict[str, str]
        Training inputs named by purpose: train, optional validation,
        config, script, and any backend-specific converted datasets.
        Empty for zero-shot.
    training_output_files : dict[str, str]
        Training outputs named by purpose, including trained_model and
        training_log, plus training_predictions for the complete training set.
        Other entries describe backend configs,
        checkpoints, metrics, or directories containing them. Empty for
        zero-shot.
    test_input_files : dict[str, str]
        Copied test datasets keyed by their original TrainingUnit.test_sets
        filenames. Paths preserve those filenames below testing_inputs/.
    test_output_files : dict[str, str]
        Prediction NPZ files keyed by the same original test filenames.
        Paths preserve the source names with the .npz extension.
    evaluation_model : str or None
        Temporary export made for evaluation, such as a frozen DeepMD
        model. The runner removes it after evaluation. None means
        evaluation can use the pretrained or fine-tuned model directly.
    result_manifest : {'results.json'}
        Serialized MLFFExperimentManifest at the bundle root, including training status
        and training-call duration.
    """

    model_config = ConfigDict(extra="forbid")

    pretrained_model: str
    training_input_files: dict[str, str] = Field(default_factory=dict)
    training_output_files: dict[str, str] = Field(default_factory=dict)
    test_input_files: dict[str, str]
    test_output_files: dict[str, str]
    evaluation_model: str | None = None
    result_manifest: Literal["results.json"] = "results.json"

    @field_validator(
        "training_input_files",
        "training_output_files",
        "test_input_files",
        "test_output_files",
    )
    @classmethod
    def validate_paths(cls, value: dict[str, str]) -> dict[str, str]:
        """Validate every bundle-relative file path in a role mapping.

        Parameters
        ----------
        value : dict[str, str]
            Mapping from logical file key or dataset name to relative POSIX
            path within the bundle directory.

        Returns
        -------
        dict[str, str]
            Validated path mapping unchanged.

        Raises
        ------
        TypeError
            If any path value is not a string.
        ValueError
            If any path is empty, absolute, drive-qualified, uses backslashes,
            or contains traversal or unnormalized segments.
        """
        for path in value.values():
            validate_submit_relative_path(path, label="bundle file")
        return value

    @field_validator("pretrained_model", "evaluation_model")
    @classmethod
    def validate_model_path(cls, value: str | None) -> str | None:
        """Validate a model path inside the bundle.

        Parameters
        ----------
        value : str or None
            Portable relative path; None denotes an absent optional file.

        Returns
        -------
        str or None
            Unchanged valid value.

        Raises
        ------
        TypeError
            If ``value`` is not a string or ``None``.
        ValueError
            If the path is absolute or contains invalid path components.
        """
        if value is not None:
            validate_submit_relative_path(value, label="bundle model")
        return value

    @model_validator(mode="after")
    def separate_temporary_model(self) -> MLFFBundleFiles:
        """Validate matching test keys, unique output paths, and temporary-model separation.

        Returns
        -------
        MLFFBundleFiles
            This validated file mapping.

        Raises
        ------
        ValueError
            If ``test_input_files`` and ``test_output_files`` do not have
            identical keys, if output paths collide with each other, or if
            temporary-model or result-manifest paths collide with permanent
            inputs or outputs.
        """
        if set(self.test_input_files) != set(self.test_output_files):
            raise ValueError(
                "test_input_files and test_output_files must cover the same "
                "test dataset keys."
            )
        output_paths = [
            *self.training_output_files.values(),
            *self.test_output_files.values(),
        ]
        if len(set(output_paths)) != len(output_paths):
            raise ValueError("Bundle output file paths must be unique.")
        permanent_paths = {
            self.pretrained_model,
            *self.training_input_files.values(),
            *self.training_output_files.values(),
            *self.test_input_files.values(),
            *self.test_output_files.values(),
        }
        if self.result_manifest in permanent_paths:
            raise ValueError("Result manifest must have its own path.")
        permanent_paths.add(self.result_manifest)
        if self.evaluation_model in permanent_paths:
            raise ValueError(
                "The temporary evaluation model must have its own path."
            )
        return self


class MLFFTrainBundle(ManagedIdentityModel):
    """Pair one exported training unit with one MLFF specification.

    Constructing this object does not copy data or run third-party
    software. write_submit_folder copies inputs and serializes a
    portable file mapping. The installed runtime writes missing configs
    and scripts, prepares backend-dependent data, trains when requested,
    and evaluates models. Packaging fields do not change the
    experiment's deterministic identity.

    Parameters
    ----------
    training_unit : TrainingUnit
        Split datasets and their recorded checksums. Reuse the same unit
        to compare different training parameters on exactly the same data.
    mlff_spec : MLFFSpec
        Pretrained weights, implementation, training and evaluation settings.
        Changing these settings produces a new specification and bundle ID.
    mlff_train_bundle_id : UUID or None, optional
        Stored ID to verify on loading. Omit it when creating a bundle.
    schema_version : Literal[1], optional
        Version of the saved bundle format. Defaults to 1.
    temper_version : str, optional
        TEMPER release used for packaging. Defaults to the installed version.
    files : MLFFBundleFiles or None, optional
        Relative input and output paths filled in by ``write_submit_folder``.
        Leave this unset for a new calculation.

    Attributes
    ----------
    training_unit : TrainingUnit
        Exported train/validation/test dataset references. Packaging records
        the absolute original split-data root for later local analysis.
        Users must keep those original datasets unchanged.
    mlff_spec : MLFFSpec
        Specification of the model, software implementation, training,
        and testing settings.
    mlff_train_bundle_id : UUID or None
        Stored deterministic identity derived from the two nested
        identities.
    schema_version : Literal[1]
        Bundle format version used when loading the serialized record.
    temper_version : str
        TEMPER release that wrote the bundle, retained for provenance.
        The runtime warns if its release differs.
    files : MLFFBundleFiles or None
        Locations of copied datasets and pretrained weights, plus
        planned training and testing files. Every path is relative to
        the bundle directory. A new local bundle has ``files=None``.
        Package it before training or evaluating the model.
    unit_type : Literal["finetune", "zeroshot"]
        Read-only mode derived from training_unit.

    Raises
    ------
    ValueError
        If recorded identities disagree with their contents, a packaged
        dataset lacks checksums, or required training inputs are missing.
        NEP-89 fine-tuning requires a separate validation set.
    """

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    _IDENTITY_FIELD_NAME: ClassVar[str] = "mlff_train_bundle_id"
    _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "training_unit",
        "mlff_spec",
    )
    _IDENTITY_SOURCE_NORMALIZERS: ClassVar[dict[str, Callable[[Any], Any]]] = {
        "training_unit": _nested_identity,
        "mlff_spec": _nested_identity,
    }
    _IDENTITY_NAMESPACE: ClassVar[UUID] = _MLFF_TRAIN_BUNDLE_ID_NAMESPACE
    _IDENTITY_SCHEMA: ClassVar[str] = "temper.mlff-train-bundle.v1"
    _IDENTITY_LABEL: ClassVar[str] = "MLFF train bundle"

    training_unit: TrainingUnit
    mlff_spec: MLFFSpec
    mlff_train_bundle_id: UUID | None = None
    schema_version: Literal[1] = 1
    temper_version: str = temper.__version__
    files: MLFFBundleFiles | None = None

    @property
    def unit_type(self) -> Literal["finetune", "zeroshot"]:
        """Return the mode implied by the nested TrainingUnit.

        Returns
        -------
        Literal["finetune", "zeroshot"]
            ``"finetune"`` when ``training_unit.train_set`` is present, or
            ``"zeroshot"`` otherwise.
        """
        return self.training_unit.unit_type

    def _validate_before_identity(self, info: ValidationInfo) -> None:
        """Require recorded inputs for execution and settings for fine-tuning.

        Parameters
        ----------
        info : ValidationInfo
            Pydantic validation info (unused).

        Raises
        ------
        ValueError
            If packaged datasets lack checksums, fine-tuning lacks training
            settings, or NEP-89 fine-tuning lacks a validation set.
        """
        if self.files is not None and not self.training_unit.dataset_sha256:
            raise ValueError(
                "Packaged bundle has no dataset checksums. Regroup and split "
                "the original domain data before creating a new bundle."
            )
        if (
            self.unit_type == "finetune"
            and self.mlff_spec.training_parameters is None
        ):
            raise ValueError(
                "Fine-tuning TrainingUnit requires non-None MLFF training"
                " parameters."
            )
        if (
            self.unit_type == "finetune"
            and self.mlff_spec.mlff_type == "nep89"
            and self.training_unit.val_set is None
        ):
            raise ValueError(
                "NEP-89 fine-tuning requires a validation dataset. Set "
                "write_validation to true and leave at least one frame "
                "for validation when splitting."
            )

    def write_submit_folder(
        self,
        target_dir: str | Path | None = None,
        *,
        bundle_write_root: str | Path | None = None,
    ) -> tuple[Path, MLFFTrainBundle]:
        """Copy inputs and write bundle.json and a launcher to a new
        directory.

        Runtime preparation creates native training configs and scripts at
        their recorded paths. Execution writes results.json with pending
        test manifests, then fills their result fields as tests finish.
        Test copies preserve original filenames and relative subdirectories.
        The packaged training unit records an absolute source root. Users must
        keep the original split datasets unchanged there for later analysis.

        Parameters
        ----------
        target_dir : str, pathlib.Path, or None, optional
            New directory to create, relative to the working directory when
            not absolute. It must not already exist. When
            omitted, a readable model/domain/bundle/attempt directory is
            allocated.
        bundle_write_root : str, pathlib.Path or None, optional
            Automatic layout root, relative to the current directory.
            Defaults to DEFAULT_BUNDLE_WRITE_ROOT or ./bundles. Cannot
            accompany target_dir.

        Returns
        -------
        tuple[pathlib.Path, MLFFTrainBundle]
            Created directory and independent packaged record matching
            bundle.json. The original bundle is unchanged.

        Raises
        ------
        FileExistsError
            If target_dir already exists.
        ValueError
            If the bundle is inconsistent, a referenced dataset is
            invalid, or a pretrained artifact no longer matches its
            recorded hash.
        OSError
            If an input cannot be read or the destination cannot be
            written.
        """
        from temper.mlff.bundle_writers.base import MLFFBundleWriter

        return MLFFBundleWriter(self).write_submit_folder(
            target_dir, bundle_write_root=bundle_write_root
        )


__all__ = ["MLFFTrainBundle", "MLFFBundleFiles"]
