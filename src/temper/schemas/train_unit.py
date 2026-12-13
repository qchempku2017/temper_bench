"""Defines persisted benchmark data units and their extxyz
references."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal
from uuid import UUID

from pydantic import (
    Field,
    field_serializer,
    field_validator,
    ValidationInfo,
)

from temper.schemas.base import DomainName, ManagedIdentityModel
from temper.utils.defaults import DEFAULT_SPLIT_RESULTS_DIR
from temper.utils.extxyz import check_extxyz_properties, iter_extxyz_metadata
from temper.utils.file_hashing import (
    cache_dataset_hashes,
    file_sha256,
    get_verification_cache,
)
from temper.utils.file_paths import validate_relative_extxyz_path

_TRAINING_UNIT_ID_NAMESPACE = UUID("a219bd97-5b63-5dc1-8543-38d74c746ecf")


class TrainingUnit(ManagedIdentityModel):
    """Persisted datasets for one fine-tuning or zero-shot benchmark.

    ``unit_type`` is derived from dataset shape rather than stored
    separately: a unit with ``train_set`` is ``"finetune"`` and a unit
    without one is ``"zeroshot"``. Fine-tuning units require a non-empty
    training dataset. Zero-shot units contain no training or validation
    dataset and reuse the same evaluation datasets as fine-tuning units
    from their ``SplitGroup``.

    A unit belongs to:
        - A specific data domain
        - A specific grouping strategy (The level of GroupedDomain)
        - A specific group produced by the grouping strategy.
        - A specific train-val split method.
        - A specific repeat_id among independent train-val-test splits
          on the group using the method (The level of SplitGroup).
        - Either a specific training-frame checkpoint or the zero-shot
          evaluation derived from one independent train-val-test split.

    The unit contains extxyz file paths containing labeled data:
        - A training set (a single file path, fine-tuning only)
        - A validation set (a single file path, optional and fine-tuning
          only)
        - A test set (a list of file paths, each corresponding to a
          tested group)

    Usually produced by ``temper.splitting.io``
    ``write_all_sets_in_split_group_to_extxyz``. It describes benchmark
    input data; it does not train or evaluate an MLFF.

    Keep every exported file unchanged at its recorded location. To correct
    a label, edit the original domain data and repeat grouping, splitting
    and the affected experiments. To compare model settings on the same
    data, use this unit in a new bundle.

    Parameters
    ----------
    domain : str
        Domain directory beneath ``root_path``.
    grouping_strategy, group_name : str
        How the domain was grouped and which group supplies the training data.
    method : str
        Selection method used to order the training frames.
    repeat_id : int
        Zero-based repeat number within the group.
    train_n_frames, val_n_frames, test_n_frames : int
        Number of frames in each role, summed over all test files for testing.
    train_n_atoms, val_n_atoms, test_n_atoms : int
        Number of atoms summed over the frames in each role. Use zero for
        training or validation when there is no corresponding file.
    train_set : str or None
        Training filename relative to the domain directory. Use None for
        a zero-shot evaluation of the pretrained model.
    test_sets : tuple[str, ...]
        Ordered test filenames relative to the domain directory.
    test_set_group_names : dict[str, str]
        Source group for each test filename, including cross-group tests.
    required_metric_names : tuple[str, ...]
        Measurements selected for this domain. An empty tuple requests none.
    val_set : str or None, optional
        Validation filename relative to the domain directory, if exported.
    root_path : pathlib.Path, optional
        Split output root. Defaults to ``DEFAULT_SPLIT_RESULTS_DIR``.
        Relative paths start at the current working directory. A leading
        ``~`` expands to the user's home directory.
    split_id : UUID or None, optional
        ID of the parent split, if known.
    training_unit_id : UUID or None, optional
        Saved ID to verify. Omit it when creating a new unit.
    dataset_sha256 : Mapping[str, str], optional
        Recorded SHA-256 checksums by filename. Construction calculates
        them for a new split and verifies supplied values before assigning
        the unit ID.
    dataset_stress : dict[str, bool], optional
        Whether each file provides stress labels. Local construction
        inspects the files. Metadata-only loading requires recorded values.

    Attributes
    ----------
    domain : str
        Name of the data domain.
    grouping_strategy : str
        Name of the grouping strategy.
    group_name : str
        Name of the group.
    method : str
        Name of the train-validation split method.
    repeat_id : int
        Nonnegative repeat ID of the independent split.
    unit_type : Literal["finetune", "zeroshot"]
        Read-only mode derived from whether train_set is present.
    train_n_frames, val_n_frames, test_n_frames : int
        Nonnegative frame counts in the training, validation and
        combined test datasets. Training counts are zero for zero-shot
        units; validation counts are zero when no validation file is
        exported.
    train_n_atoms, val_n_atoms, test_n_atoms : int
        Total atoms across the corresponding frames, with the same
        absence conventions as the frame counts.
    split_id : UUID or None
        Identity of the SplitGroup that produced this unit. None
        means no parent split was supplied during construction.
    training_unit_id : UUID or None
        Stored, system-managed identity. None requests identity creation
        and is populated before a valid model is returned. Hashed units
        include dataset checksums in the version-1 identity definition.
    train_set : str or None
        Training filename, relative to root_path/domain; None for
        zero-shot.
    required_metric_names : tuple[str, ...]
        Domain-wide selection copied from the split. An empty tuple disables analysis.
    dataset_stress : dict[str, bool]
        Stress availability for each referenced file, verified locally and retained
        for execution where the original datasets are unavailable.
    test_set_group_names : dict[str, str]
        Each exported test filename mapped to its source group.
    test_sets : tuple[str, ...]
        Test filenames, relative to root_path/domain, in evaluation
        order.
    val_set : str or None
        Validation filename, relative to root_path/domain; None when
        absent.
    root_path : Path
        Movable dataset root, default DEFAULT_SPLIT_RESULTS_DIR.
        Relative roots resolve against the current working directory,
        not a JSON file's parent. Files are read from
        root_path/domain/filename.
    dataset_sha256 : Mapping[str, str]
        Read-only checksums of the entire exported files. Metadata-only
        inspection can preserve an empty mapping, but such a record
        cannot be used for execution.

    Raises
    ------
    ValueError
        If metadata or dataset paths are invalid, supplied hashes do not match
        the files, or the saved identity does not match the complete record.
    OSError
        If a dataset needed for hashing or verification cannot be read.

    Notes
    -----
    Use ``context={"verify_files": False}`` with ``model_validate`` or
    ``from_json_file`` to inspect metadata without the original files.
    Remote execution checks the copied inputs against the recorded hashes.
    Normal local loading, saving and packaging check the original files.
    Changing a file does not update an existing object or its identity.
    """

    _IDENTITY_FIELD_NAME: ClassVar[str] = "training_unit_id"
    _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "split_id",
        "domain",
        "grouping_strategy",
        "group_name",
        "method",
        "repeat_id",
        "train_n_frames",
        "train_set",
        "test_sets",
        "val_set",
        "dataset_sha256",
    )
    _IDENTITY_SOURCE_NORMALIZERS: ClassVar[dict[str, Callable[[Any], Any]]] = {
        "dataset_sha256": dict,
    }
    _IDENTITY_NAMESPACE: ClassVar[UUID] = _TRAINING_UNIT_ID_NAMESPACE
    _IDENTITY_SCHEMA: ClassVar[str] = "temper.training-unit.v1"
    _IDENTITY_LABEL: ClassVar[str] = "training-unit"

    domain: DomainName
    grouping_strategy: str
    group_name: str
    method: str

    repeat_id: int = Field(
        ge=0,
    )

    train_n_frames: int = Field(
        ge=0,
    )
    val_n_frames: int = Field(
        ge=0,
    )
    test_n_frames: int = Field(
        ge=0,
    )

    train_n_atoms: int = Field(
        ge=0,
    )
    val_n_atoms: int = Field(
        ge=0,
    )
    test_n_atoms: int = Field(
        ge=0,
    )

    split_id: UUID | None = None

    train_set: str | None

    required_metric_names: tuple[str, ...]
    test_set_group_names: dict[str, str]
    test_sets: tuple[str, ...]

    val_set: str | None = None

    root_path: Path = Field(
        default=DEFAULT_SPLIT_RESULTS_DIR,
        validate_default=True,
    )
    training_unit_id: UUID | None = None
    dataset_stress: dict[str, bool] = Field(default_factory=dict)
    dataset_sha256: Mapping[str, str] = Field(default_factory=dict, frozen=True)

    @field_serializer("dataset_sha256")
    def _serialize_checksums(self, value: Mapping[str, str]) -> dict[str, str]:
        """Write the read-only checksum mapping as ordinary JSON fields.

        Parameters
        ----------
        value : Mapping[str, str]
            Original split filenames and recorded SHA-256 digests.

        Returns
        -------
        dict[str, str]
            Independent dictionary suitable for serialization.
        """
        return dict(value)

    def resolve_local_dataset_path(self, filename: str) -> Path:
        """Resolve an original local dataset file within this unit's domain.

        Parameters
        ----------
        filename : str
            Relative .extxyz filename within root_path/domain, including any
            subdirectories. Absolute paths and parent traversal are rejected.
            The filename need not appear in this unit's recorded datasets.

        Returns
        -------
        pathlib.Path
            Absolute path to an existing file, with symbolic links resolved.
            A leading ``~`` expands to the user's home directory. A relative
            root starts at the current working directory. This path points
            to the original file. Execution copies have separate paths.
            No file contents are read or modified.

        Raises
        ------
        ValueError
            If the filename is invalid, the resolved path leaves the domain
            directory, or the target is not an existing file.
        TypeError
            If filename is not a string.
        OSError
            If filesystem path resolution fails.
        """
        validate_relative_extxyz_path(filename)
        domain_root = (self.root_path.expanduser() / self.domain).resolve()
        source = (domain_root / filename).resolve()
        try:
            source.relative_to(domain_root)
        except ValueError as error:
            raise ValueError(
                f"TrainingUnit dataset escapes its domain root: {filename!r}."
            ) from error
        if not source.is_file():
            raise ValueError(f"TrainingUnit dataset does not exist: {source}.")
        return source

    @staticmethod
    def _dataset_has_stress(source: Path) -> bool:
        """Inspect an extxyz file for consistent energy, force and stress labels.

        Parameters
        ----------
        source : Path
            Resolved local dataset file.

        Returns
        -------
        bool
            True when every frame has stress.

        Raises
        ------
        ValueError
            If the file is empty, a frame lacks energy or forces, or stress
            availability varies between frames.
        """
        has_stress: bool | None = None
        frame_count = 0
        for frame_index, frame in enumerate(iter_extxyz_metadata(source)):
            frame_count += 1
            frame_has_stress = check_extxyz_properties(
                frame,
                source=f"{source} frame {frame_index}",
            )
            if has_stress is not None and frame_has_stress != has_stress:
                raise ValueError(
                    f"{source} mixes frames with and without stress labels."
                )
            has_stress = frame_has_stress
        if frame_count == 0:
            raise ValueError(f"MLFF dataset is empty: {source}.")
        return bool(has_stress)

    def has_stress(self, filename: str) -> bool:
        """Look up stress availability without opening a dataset.

        Parameters
        ----------
        filename : str
            Original relative training, validation or test filename.

        Returns
        -------
        bool
            True when every frame has stress labels.

        Raises
        ------
        KeyError
            If the filename is outside this training unit.
        """
        return self.dataset_stress[filename]

    @property
    def unit_type(self) -> Literal["finetune", "zeroshot"]:
        """Return the benchmark mode implied by the training-set shape.

        Returns
        -------
        Literal["finetune", "zeroshot"]
            ``"finetune"`` when ``train_set`` is present, or ``"zeroshot"``
            when ``train_set`` is ``None``.
        """
        return "finetune" if self.train_set is not None else "zeroshot"

    @field_serializer("root_path")
    def serialize_root_path(self, value: Path) -> str:
        """Serialize the movable root as a portable path string.

        Parameters
        ----------
        value : pathlib.Path
            Dataset root path to serialize.

        Returns
        -------
        str
            String representation of ``value``.
        """
        return str(value)

    @field_serializer("split_id")
    def serialize_split_id(self, value: UUID | None) -> str | None:
        """Serialize the parent identity as a standard UUID string.

        Parameters
        ----------
        value : uuid.UUID or None
            Parent split identity to serialize.

        Returns
        -------
        str or None
            Canonical UUID string, or ``None`` when ``value`` is ``None``.
        """
        return None if value is None else str(value)

    @field_validator("root_path", mode="before")
    @classmethod
    def load_monty_root_path(cls, value: Any) -> Any:
        """Accept path dictionaries written by earlier Monty encoders.

        Parameters
        ----------
        value : Any
            Raw ``root_path`` value or Monty-encoded ``pathlib`` dictionary.

        Returns
        -------
        Any
            Extracted path string if ``value`` is a Monty ``pathlib``
            dictionary, otherwise ``value`` unchanged.
        """
        if isinstance(value, dict) and value.get("@module") == "pathlib":
            return value.get("string", value)
        return value

    @field_validator("split_id", mode="before")
    @classmethod
    def load_monty_split_id(cls, value: Any) -> Any:
        """Accept UUID dictionaries written by Monty encoders.

        Parameters
        ----------
        value : Any
            Raw ``split_id`` value or Monty-encoded ``uuid`` dictionary.

        Returns
        -------
        Any
            Extracted UUID string if ``value`` is a Monty ``uuid``
            dictionary, otherwise ``value`` unchanged.
        """
        if isinstance(value, dict) and value.get("@module") == "uuid":
            return value.get("string", value)
        return value

    def _validate_before_identity(self, info: ValidationInfo) -> None:
        """Validate dataset metadata and, on construction, verify local files.

        During ordinary construction (``verify_files=True``), hashes and
        stress-label availability are read from ``root_path / domain`` and
        populated before identity finalization. With ``verify_files=False``,
        only recorded metadata are validated without accessing local files.

        Parameters
        ----------
        info : ValidationInfo
            Validation context. Set ``verify_files=False`` to inspect
            recorded metadata without accessing the original split.

        Raises
        ------
        ValueError
            If any dataset filename is not a safe relative ``.extxyz`` path,
            if a resolved file escapes its domain directory, if recorded
            hashes or stress labels disagree with disk contents, if
            ``dataset_sha256`` (when populated), ``dataset_stress``, or
            ``test_set_group_names`` does not match the referenced datasets,
            if any SHA-256 digest is malformed, if training and validation
            datasets disagree on stress availability, if test or metric names
            are not unique, or if frame/atom counts disagree with
            ``unit_type`` or ``val_set``.
        OSError
            If a required source dataset file cannot be read during file
            verification.
        """
        names = set(self.test_sets)
        names.update(
            name for name in (self.train_set, self.val_set) if name is not None
        )
        for name in names:
            validate_relative_extxyz_path(name)

        if self.dataset_sha256:
            if set(self.dataset_sha256) != names:
                raise ValueError(
                    "dataset_sha256 must cover exactly the training, "
                    "validation and test files."
                )
            if any(
                len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                for digest in self.dataset_sha256.values()
            ):
                raise ValueError(
                    "Dataset digests must be lowercase SHA-256 strings."
                )

        if not self._identity_initialized:
            if (info.context or {}).get("verify_files", True):
                if self.training_unit_id is not None and not self.dataset_sha256:
                    raise ValueError(
                        "Saved training unit has no dataset checksums. "
                        "Regroup and split the original domain data."
                    )
                root = (self.root_path.expanduser() / self.domain).resolve()
                cache = get_verification_cache()
                hashes: dict[str, str] = {}
                stress: dict[str, bool] = {}
                for name in names:
                    path = (root / name).resolve()
                    if not path.is_relative_to(root):
                        raise ValueError("Dataset escapes its domain directory.")
                    cached = cache.get(path) if cache is not None else None
                    digest = cached[0] if cached is not None else file_sha256(path)
                    if self.dataset_sha256 and digest != self.dataset_sha256[name]:
                        raise ValueError(
                            f"Dataset bytes changed: {path}. Restore the original "
                            "split file or regroup and split the corrected domain data."
                        )
                    hashes[name] = digest
                    if cached is None:
                        stress[name] = self._dataset_has_stress(path)
                        if cache is not None:
                            cache[path] = digest, stress[name]
                    else:
                        stress[name] = cached[1]
                if self.dataset_stress and self.dataset_stress != stress:
                    raise ValueError(
                        "Recorded stress availability differs from the dataset labels."
                    )
                object.__setattr__(self, "dataset_sha256", hashes)
                object.__setattr__(self, "dataset_stress", stress)
            object.__setattr__(self, "dataset_sha256", MappingProxyType(self.dataset_sha256))

        if set(self.dataset_stress) != names:
            raise ValueError("dataset_stress must cover exactly the referenced datasets.")
        if (
                self.train_set and self.val_set
                and self.has_stress(self.train_set) != self.has_stress(self.val_set)
        ):
            raise ValueError("Training and validation datasets disagree on stress availability.")
        if set(self.test_set_group_names) != set(self.test_sets) or any(
            not group.strip() for group in self.test_set_group_names.values()
        ):
            raise ValueError("test_set_group_names must name the group of every test file.")
        if len(set(self.test_sets)) != len(self.test_sets):
            raise ValueError("Test filenames must be unique.")
        if len(set(self.required_metric_names)) != len(self.required_metric_names) or any(
            not name.strip() for name in self.required_metric_names
        ):
            raise ValueError("Metric names must be distinct and nonempty.")
        if self.unit_type == "finetune":
            if self.train_n_frames <= 0:
                raise ValueError(
                    "Fine-tuning TrainingUnit requires train_n_frames > 0."
                )
            if self.train_n_atoms <= 0:
                raise ValueError(
                    "Fine-tuning TrainingUnit requires train_n_atoms > 0."
                )
            if self.val_set is not None:
                if self.val_n_frames <= 0:
                    raise ValueError(
                        "Fine-tuning TrainingUnit with val_set requires "
                        "val_n_frames > 0."
                    )
                if self.val_n_atoms <= 0:
                    raise ValueError(
                        "Fine-tuning TrainingUnit with val_set requires "
                        "val_n_atoms > 0."
                    )
            else:
                if self.val_n_frames != 0:
                    raise ValueError(
                        "Fine-tuning TrainingUnit without val_set requires "
                        "val_n_frames == 0."
                    )
                if self.val_n_atoms != 0:
                    raise ValueError(
                        "Fine-tuning TrainingUnit without val_set requires "
                        "val_n_atoms == 0."
                    )
        else:
            if self.train_n_frames != 0:
                raise ValueError(
                    "Zero-shot TrainingUnit requires train_n_frames == 0."
                )
            if self.train_n_atoms != 0:
                raise ValueError(
                    "Zero-shot TrainingUnit requires train_n_atoms == 0."
                )
            if self.val_set is not None:
                raise ValueError(
                    "Zero-shot TrainingUnit cannot reference a validation set."
                )
            if self.val_n_frames != 0:
                raise ValueError(
                    "Zero-shot TrainingUnit requires val_n_frames == 0."
                )
            if self.val_n_atoms != 0:
                raise ValueError(
                    "Zero-shot TrainingUnit requires val_n_atoms == 0."
                )


@cache_dataset_hashes()
def load_training_units(
    path: str | Path, *, verify_files: bool = True
) -> list[TrainingUnit]:
    """Load a JSON list of units, hashing shared datasets once in this
    operation.

    Parameters
    ----------
    path : str or Path
        JSON manifest path. Expands ``~`` and resolves relative paths against
        the current working directory. Dataset ``root_path`` values retain
        their own current-directory interpretation.
    verify_files : bool, default True
        True verifies saved checksums against the original files. False
        preserves recorded values without opening the datasets, for
        inspection only. A changed file requires a new split from the
        corrected domain data.

    Returns
    -------
    list[TrainingUnit]
        Validated records in file order. No persistent size/time cache
        is used.

    Raises
    ------
    ValueError
        If the file is not a JSON list, an identity is invalid, or data
        changed.
    OSError
        If the manifest or a required dataset cannot be read.
    """
    resolved_path = Path(path).expanduser().resolve()
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Training-unit manifest must contain a JSON list.")
    context = {"verify_files": verify_files}
    return [
        TrainingUnit.model_validate(item, context=context) for item in data
    ]
