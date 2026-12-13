"""Defines persisted schemas for frame references and train, validation,
and test splits.

These models store references and split metadata, not atomic structures
or descriptors.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
from typing import Any, ClassVar, Literal, Self
from uuid import UUID

import numpy as np
from pydantic import (
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from temper.schemas.base import (
    DomainName,
    ManagedIdentityModel,
    MSONableModel,
)
from temper.schemas.quests_adapter import QuestsAdapterConfig
from temper.utils.defaults import (
    DEFAULT_DATA_DIR,
    DEFAULT_SPLIT_RESULTS_DIR,
    DEFAULT_SPLIT_REPEATS,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIOS,
    DEFAULT_MAX_N_TRAIN,
    DEFAULT_METADATA_FILE,
)
from temper.schemas.entropy import EntropyProfile
from temper.schemas.frame_reference import FrameReference

_SPLIT_ID_NAMESPACE = UUID("c04a0d94-c7f1-5ef4-b45e-1f9de274c99d")


class SplitConfig(MSONableModel):
    """Configuration for splitting a grouped domain into
    train/validation/test sets.

    Parameters
    ----------
    root_path : pathlib.Path or str, optional
        Source root containing one directory per domain. Defaults to
        ``DEFAULT_DATA_DIR``. Relative paths start at the working directory.
    output_path : pathlib.Path or str, optional
        Root for the exported domain directories. Defaults to
        ``DEFAULT_SPLIT_RESULTS_DIR``. Repeating the command here can replace
        an earlier split. Keep earlier exports if you need their results.
    domains : list[str] or None, optional
        Limit the split to these domain directories. None discovers them.
    split_repeats : int, optional
        Independent partitions per group. Defaults to ``DEFAULT_SPLIT_REPEATS``.
    seed : int or None, optional
        Nonnegative seed used to derive the two lists of seeds below.
        Omitting it generates a seed saved in the reproduction file.
    trainval_test_split_seeds, train_val_split_seeds : list[int], optional
        One seed per repeat for holding out tests and selecting training
        frames, respectively. Supplied lists take precedence over derivation.
    test_ratio : float, optional
        Fraction of all frames held out for testing. Defaults to ``DEFAULT_TEST_RATIO``.
    requested_train_ratios : list[float], optional
        Fractions of the remaining frames to use for training. Defaults to
        ``DEFAULT_TRAIN_RATIOS``. Each value must lie strictly between 0 and 1.
    max_train_size : int, optional
        Largest allowed training set in frames. Defaults to ``DEFAULT_MAX_N_TRAIN``.
        Larger requests cause all requested sizes to scale down together.
    train_val_split_method : {"quests", "random"}, default "quests"
        Rank candidates by information gain after a random start or draw
        all training frames at random.
    quests_adapter_config : QuestsAdapterConfig, optional
        Descriptor and entropy options. Both methods use the default
        QUESTS settings when these options are omitted.
    write_validation : bool, default False
        Export the frames left over at each size. Required for NEP-89 training.
    write_extra_tests : bool, default True
        Export the extra test groups specified by the grouping.

    Attributes
    ----------
    root_path : pathlib.Path
        Path to the root directory of the dataset.
    output_path : pathlib.Path
        Directory in which split artifacts and exported datasets are
        written.
    domains : list[str] | None
        Domain directory names to split. Call :meth:`resolve_domains` to
        replace ``None`` with the sorted direct child directories of
        ``root_path`` that contain the configured metadata filename.
    split_repeats : int
        Positive number of times to repeat the split. See default in
        ``temper.utils.defaults``.
    seed : int
        Random seed for reproducing the split. Must record a non-negative
        int value. If not provided, will generate a random seed.
    trainval_test_split_seeds : list[int]
        List of non-negative integer seeds for splitting the trainval and
        test sets. Not recommended to set directly as these will be
        automatically generated from the provided ``seed``.
    train_val_split_seeds : list[int]
        List of non-negative integer seeds for splitting the train and
        validation sets. Not recommended to set directly as these will be
        automatically generated from the provided ``seed``.
    test_ratio : float
        Finite ratio of the test set to the total number of frames, strictly
        between 0 and 1. See default in ``temper.utils.defaults``.
    requested_train_ratios : list[float]
        Non-empty list of finite requested train ratios strictly in ``(0, 1)``.
        If not provided, will use ``DEFAULT_TRAIN_RATIOS``. See default in
        ``temper.utils.defaults``.
    max_train_size : int
        Positive maximum number of training frames. If not provided, will use
        ``DEFAULT_MAX_N_TRAIN``. See default in ``temper.utils.defaults``.
    train_val_split_method : Literal["random", "quests"]
        Method to use for splitting the train and validation sets. Must
        be either ``"random"`` or ``"quests"``.
    quests_adapter_config : QuestsAdapterConfig
        Configuration for the Quests adapter. If not provided, will use
        all default settings. See ``temper.schemas.quests_adapter``
        ``QuestsAdapterConfig`` for details. Its default
        ``device="auto"`` routing checks reported GPU availability but
        does not preflight PyTorch kernel compatibility with the GPU
        architecture.
    write_validation : bool
        Write the unused frames in the training and validation pool to
        a validation file for each size. For example, training on 60
        of 80 frames leaves 20 for validation. With False, the split
        still records which frames remain. An empty set produces no file.
    write_extra_tests : bool
        Include the test sets of the other groups named in the grouping.

    Raises
    ------
    ValueError
        If a setting is unknown, a ratio is invalid or the supplied
        seeds do not match the number of repeats.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    root_path: Path = Field(
        default=DEFAULT_DATA_DIR,
        validate_default=True,
    )  # Explicitly request conversion of str to Path.
    output_path: Path = Field(
        default=DEFAULT_SPLIT_RESULTS_DIR,
        validate_default=True,
    )
    domains: list[DomainName] | None = None
    split_repeats: int = Field(default=DEFAULT_SPLIT_REPEATS, ge=1)

    seed: int = Field(
        ge=0,
        default_factory=lambda: int(
            np.random.default_rng().integers(0, 2**32, dtype=np.uint32)
        ),
    )
    trainval_test_split_seeds: list[int] = Field(default_factory=list)
    train_val_split_seeds: list[int] = Field(default_factory=list)

    test_ratio: float = Field(
        default=DEFAULT_TEST_RATIO, gt=0.0, lt=1.0, allow_inf_nan=False
    )

    requested_train_ratios: list[float] = Field(
        default_factory=lambda: list(DEFAULT_TRAIN_RATIOS)
    )

    max_train_size: int = Field(default=DEFAULT_MAX_N_TRAIN, ge=1)

    train_val_split_method: Literal["random", "quests"] = "quests"

    quests_adapter_config: QuestsAdapterConfig = Field(
        default_factory=QuestsAdapterConfig
    )

    write_validation: bool = False
    write_extra_tests: bool = True

    @field_validator("requested_train_ratios")
    @classmethod
    def _validate_requested_train_ratios(
        cls, value: list[float]
    ) -> list[float]:
        """Require a non-empty list of finite ratios strictly in ``(0, 1)``.

        Parameters
        ----------
        value : list[float]
            Requested training-set fractions.

        Returns
        -------
        list[float]
            Validated ratios unchanged.

        Raises
        ------
        ValueError
            If ``value`` is empty or any entry is non-finite or outside
            ``(0, 1)``.
        """
        if not value:
            raise ValueError("requested_train_ratios must not be empty.")
        if any(not math.isfinite(ratio) or not (0.0 < ratio < 1.0) for ratio in value):
            raise ValueError(
                "requested_train_ratios must contain finite values in (0, 1), "
                f"got {value}."
            )
        return value

    @field_validator("trainval_test_split_seeds", "train_val_split_seeds")
    @classmethod
    def _validate_seed_lists(cls, value: list[int]) -> list[int]:
        """Require every derived or supplied split seed to be non-negative.

        Parameters
        ----------
        value : list[int]
            Seed list for repeated splits.

        Returns
        -------
        list[int]
            Validated non-negative integer seed list.

        Raises
        ------
        ValueError
            If any seed is negative.
        """
        if any(seed < 0 for seed in value):
            raise ValueError(
                f"Split seeds must be non-negative integers, got {value}."
            )
        return value

    def resolve_domains(
        self,
        metadata_file_name: str = DEFAULT_METADATA_FILE,
    ) -> Self:
        """Return a config with automatic domain discovery materialized.

        Parameters
        ----------
        metadata_file_name : str, optional
            Metadata filename that identifies a domain subdirectory under
            ``root_path``. Defaults to ``DEFAULT_METADATA_FILE``.

        Returns
        -------
        Self
            ``self`` unchanged if ``domains`` is already set, or a new
            :class:`SplitConfig` copy with ``domains`` populated in sorted
            order.

        Raises
        ------
        ValueError
            If ``domains`` is ``None`` and ``root_path`` is not an existing
            directory.
        """
        if self.domains is not None:
            return self

        root_path = self.root_path.expanduser().resolve()
        if not root_path.is_dir():
            raise ValueError(f"Data root is not a directory: {root_path}")

        domains = sorted(
            path.name
            for path in root_path.iterdir()
            if path.is_dir() and (path / metadata_file_name).is_file()
        )
        return self.model_copy(update={"domains": domains})

    @field_serializer("root_path", "output_path")
    def serialize_paths(self, value: Path) -> str:
        """Serialize configuration paths portably instead of as Monty path objects.

        Parameters
        ----------
        value : pathlib.Path
            Path field value to serialize.

        Returns
        -------
        str
            String representation of ``value``.
        """
        return str(value)

    @field_validator("root_path", "output_path", mode="before")
    @classmethod
    def load_monty_paths(cls, value: Any) -> Any:
        """Accept path dictionaries written by earlier Monty/Pydantic encoders.

        Parameters
        ----------
        value : Any
            Raw path value or Monty-encoded ``pathlib`` dictionary.

        Returns
        -------
        Any
            Unwrapped path string when ``value`` is a Monty ``pathlib``
            dictionary, otherwise ``value`` unchanged.
        """
        if isinstance(value, dict) and value.get("@module") == "pathlib":
            return value.get("string", value)
        return value

    @model_validator(mode="before")
    @classmethod
    def fill_defaults(cls, data: Any) -> Any:
        """Fill defaults that depend on other input fields.

        Parameters
        ----------
        data : Any
            Raw input mapping or object for :class:`SplitConfig`.

        Returns
        -------
        Any
            Input dictionary with ``seed``, ``trainval_test_split_seeds``, and
            ``train_val_split_seeds`` populated when omitted.

        Raises
        ------
        ValueError
            If ``split_repeats`` is not a positive integer, ``seed`` is not a
            non-negative integer, or the length of
            ``trainval_test_split_seeds`` or ``train_val_split_seeds`` does
            not match ``split_repeats``.
        """
        if data is None:
            data = {}

        if not isinstance(data, dict):
            return data

        data = dict(data)

        split_repeats = data.get(
            "split_repeats",
            DEFAULT_SPLIT_REPEATS,
        )
        if (
            isinstance(split_repeats, bool)
            or not isinstance(split_repeats, int)
            or split_repeats < 1
        ):
            raise ValueError(
                f"split_repeats must be a positive integer, got {split_repeats!r}."
            )

        if data.get("seed") is None:
            data["seed"] = int(
                np.random.default_rng().integers(0, 2**32, dtype=np.uint32)
            )
        else:
            seed_val = data["seed"]
            if (
                isinstance(seed_val, bool)
                or not isinstance(seed_val, int)
                or seed_val < 0
            ):
                raise ValueError(
                    f"seed must be a non-negative integer, got {seed_val!r}."
                )
        rng = np.random.default_rng(data["seed"])

        if data.get("trainval_test_split_seeds") is None:
            data["trainval_test_split_seeds"] = [
                int(rng.integers(0, 2**32, dtype=np.uint32))
                for _ in range(split_repeats)
            ]

        if data.get("train_val_split_seeds") is None:
            data["train_val_split_seeds"] = [
                int(rng.integers(0, 2**32, dtype=np.uint32))
                for _ in range(split_repeats)
            ]

        # Check length of seeds are valid.
        if len(data["trainval_test_split_seeds"]) != split_repeats:
            raise ValueError(
                "Length of trainval_test_split_seeds"
                f" ({len(data['trainval_test_split_seeds'])}) does not match"
                f" split_repeats ({split_repeats})."
            )
        if len(data["train_val_split_seeds"]) != split_repeats:
            raise ValueError(
                "Length of train_val_split_seeds"
                f" ({len(data['train_val_split_seeds'])}) does not match"
                f" split_repeats ({split_repeats})."
            )

        return data


class TrainValSplitTrajectory(MSONableModel):
    """A single train/validation trajectory for one splitting method.

    Both the ``"random"`` method and the ``"quests"`` (QUESTS
    maximum-entropy) method use this single output convention: an
    ordered ``selected_frames`` tuple plus ordered
    ``additional_trainval_frames`` form the complete train/validation
    inventory. Prefixes of ``selected_frames`` define nested training
    sets at strictly increasing ``requested_train_sizes``.

    At checkpoint index ``i``, validation is the remaining selected
    suffix followed by ``additional_trainval_frames`` (see
    :meth:`get_val_set`).

    Parameters
    ----------
    method : Literal["random", "quests"]
        Splitting method that produced this trajectory. Must be either
        ``"random"`` or ``"quests"``.
    seed : int or None, optional
        Random seed used when partitioning train and validation frames.
        Required (non-None) for both methods because both use random
        initialization, and ``"random"`` further uses it at every incremental
        selection step.
    requested_train_sizes : tuple[int, ...]
        Strictly increasing requested training sizes. Each is the size of a
        nested training prefix of ``selected_frames``.
    selected_frames : tuple[FrameReference, ...]
        Ordered selected-frame tuple; the first ``s`` frames form the training
        set of size ``s``.
    additional_trainval_frames : tuple[FrameReference, ...], optional
        Additional frames in the original train+validation dataset that were
        not selected in ``selected_frames``. These frames belong to the
        validation set. Defaults to an empty tuple.
    entropy_profile : EntropyProfile or None, optional
        QUESTS maximum-entropy profile with one point per incremental
        selection step. ``None`` before evaluation; a complete profile once
        evaluated.

    Attributes
    ----------
    method : Literal["random", "quests"]
        Splitting method that produced this trajectory.
    seed : int | None
        Random seed used when partitioning train and validation frames.
    requested_train_sizes : tuple[int, ...]
        Strictly increasing requested training sizes.
    selected_frames : tuple[FrameReference, ...]
        Ordered selected-frame tuple whose prefixes define nested training
        sets.
    additional_trainval_frames : tuple[FrameReference, ...]
        Remaining train+validation frames excluded from ``selected_frames``
        that are always included in validation sets.
    entropy_profile : EntropyProfile | None
        QUESTS maximum-entropy profile across selection steps, or ``None``
        when not evaluated.
    """

    #: Supported train-val splitting methods.
    SUPPORTED_TRAIN_VAL_SPLIT_METHODS: ClassVar[tuple[str, ...]] = (
        "random",
        "quests",
    )
    model_config = ConfigDict(validate_assignment=True)

    method: Literal["random", "quests"]
    seed: int | None = None

    requested_train_sizes: tuple[int, ...]
    selected_frames: tuple[FrameReference, ...]
    additional_trainval_frames: tuple[FrameReference, ...] = Field(
        default_factory=tuple
    )
    entropy_profile: EntropyProfile | None = None

    @model_validator(mode="after")
    def validate_trajectory(self) -> TrainValSplitTrajectory:
        """Validate seed, requested sizes, selected frames, and profile.

        Returns
        -------
        TrainValSplitTrajectory
            This validated trajectory instance.

        Raises
        ------
        ValueError
            If ``method`` is unsupported, ``seed`` is ``None``,
            ``requested_train_sizes`` is empty, non-positive, not strictly
            increasing, or exceeds ``len(selected_frames)``, or if duplicate
            or overlapping frame references are present.
        """
        if self.method not in self.SUPPORTED_TRAIN_VAL_SPLIT_METHODS:
            raise ValueError(
                "method must be one of"
                f" {self.SUPPORTED_TRAIN_VAL_SPLIT_METHODS}, got"
                f" {self.method}."
            )

        if self.seed is None:
            raise ValueError("Require a non-None seed.")
        if self.seed < 0:
            raise ValueError(
                f"seed must be a non-negative integer, got {self.seed}."
            )

        requested = self.requested_train_sizes
        if not requested:
            raise ValueError("requested_train_sizes must not be empty.")
        for i, size in enumerate(requested):
            if size <= 0:
                raise ValueError(
                    f"requested_train_sizes[{i}] must be positive, got {size}."
                )
            if i > 0 and size <= requested[i - 1]:
                raise ValueError(
                    "requested_train_sizes must be strictly increasing; "
                    f"index {i} has {size} after {requested[i - 1]}."
                )
            if size > len(self.selected_frames):
                raise ValueError(
                    f"requested_train_sizes[{i}] = {size} exceeds the number"
                    f" of selected_frames ({len(self.selected_frames)})."
                )

        selected_identities = [ref.identity for ref in self.selected_frames]
        if len(set(selected_identities)) != len(selected_identities):
            raise ValueError(
                "selected_frames must not contain duplicate frames."
            )
        additional_identities = [
            ref.identity for ref in self.additional_trainval_frames
        ]
        if len(set(additional_identities)) != len(additional_identities):
            raise ValueError(
                "additional_trainval_frames must not contain duplicate frames."
            )
        overlap = set(selected_identities) & set(additional_identities)
        if overlap:
            raise ValueError(
                "additional_trainval_frames must be disjoint from"
                " selected_frames; overlap starts with"
                f" {next(iter(overlap))!r}."
            )

        return self

    def get_train_set(
        self, requested_train_size_index: int
    ) -> list[FrameReference]:
        """Return the training references for a requested training size.

        The training set is the prefix of :attr:`selected_frames` of
        length ``requested_size``.

        Parameters
        ----------
        requested_train_size_index : int
            Index of the requested training set size in
            :attr:`requested_train_sizes`.

        Returns
        -------
        list[FrameReference]
            Ordered training set references.

        Raises
        ------
        IndexError
            If ``requested_train_size_index`` is out of range for
            :attr:`requested_train_sizes`.
        """
        return list(
            self.selected_frames[
                : self.requested_train_sizes[requested_train_size_index]
            ]
        )

    def get_val_set(
        self, requested_train_size_index: int
    ) -> list[FrameReference]:
        """Return the validation references for a requested training
        size.

        The validation set is the complement of the training prefix
        within the trajectory's embedded complete train+validation
        inventory, preserving inventory order.

        Parameters
        ----------
        requested_train_size_index : int
            Index of the requested training set size in
            :attr:`requested_train_sizes`.

        Returns
        -------
        list[FrameReference]
            Validation references by concatenating
            selected_frames[requested_size:] and
            additional_trainval_frames.

        Raises
        ------
        IndexError
            If ``requested_train_size_index`` is out of range for
            :attr:`requested_train_sizes`.
        """
        size = self.requested_train_sizes[requested_train_size_index]
        return [
            *self.selected_frames[size:],
            *self.additional_trainval_frames,
        ]


class SplitGroup(ManagedIdentityModel):
    """Persisted top-level result of splitting a data group.

    This is the persisted (reference-only) result schema for splitting a
    single data group into train/validation/test. It stores provenance
    (the identity of the domain/group and split configuration), a
    singular :class:`TrainValSplitTrajectory`, and the test references.
    The trajectory itself contains the complete train+validation
    inventory.

    Only frame references are stored; structures and descriptors are
    never stored.

    ``split_id`` is a stored, system-managed UUIDv5 identity for the
    complete persisted split definition. It is computed for newly constructed
    objects without an ID, verified once when an ID is loaded, and
    regenerated after validated reassignment of an identity-defining
    field.

    Identity-bearing collections are stored as tuples. To change
    trajectory membership on an existing split, build a replacement
    trajectory and assign it to ``train_val_split_trajectory`` so the
    parent can validate the change and regenerate ``split_id``.

    Parameters
    ----------
    **data : object
        Values for the fields below. Supply the domain-wide metric selection
        when constructing a split directly.

    Attributes
    ----------
    domain, grouping_strategy, group_name : str
        Source domain, grouping strategy and name of the group that was split.
    required_metric_names : tuple[str, ...]
        Domain-wide analyses inherited from the grouped source files. These
        names are passed to every exported training unit and do not define split_id.
    test_set : tuple[FrameReference, ...]
        Held-out frames from the current group. The exporter adds any cross-tests.
    extra_tested_groups : tuple[str, ...]
        Other test groups in the same domain and grouping strategy.
    test_ratio : float
        Requested fraction of held-out frames, strictly between zero and one.
    trainval_test_split_seed : int
        Seed for randomly separating the train-validation pool from the test set.
    train_val_split_trajectory : TrainValSplitTrajectory
        Training checkpoints and remaining validation frames for this split method.
    repeat_id : int
        Index of this independent split of the group.
    quests_adapter_config : QuestsAdapterConfig or None
        Descriptor, entropy and device settings for QUESTS selection and entropy
        evaluation, including entropy profiles of random trajectories. None means
        the split was produced without QUESTS evaluation.
    split_id : UUID or None
        System-managed identity. An omitted ID is populated during construction.
    """

    _IDENTITY_FIELD_NAME: ClassVar[str] = "split_id"
    _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "domain",
        "grouping_strategy",
        "group_name",
        "test_set",
        "extra_tested_groups",
        "test_ratio",
        "trainval_test_split_seed",
        "train_val_split_trajectory.method",
        "train_val_split_trajectory.seed",
        "train_val_split_trajectory.requested_train_sizes",
        "train_val_split_trajectory.selected_frames",
        "train_val_split_trajectory.additional_trainval_frames",
        "repeat_id",
        "quests_adapter_config",
    )
    _IDENTITY_SOURCE_NORMALIZERS: ClassVar[dict[str, Callable[[Any], Any]]] = {
        "extra_tested_groups": lambda groups: sorted(set(groups)),
    }
    _IDENTITY_NAMESPACE: ClassVar[UUID] = _SPLIT_ID_NAMESPACE
    _IDENTITY_SCHEMA: ClassVar[str] = "temper.split-group.v1"
    _IDENTITY_LABEL: ClassVar[str] = "split"

    domain: DomainName
    required_metric_names: tuple[str, ...]
    grouping_strategy: str
    group_name: str
    test_set: tuple[FrameReference, ...]
    extra_tested_groups: tuple[str, ...]
    test_ratio: float
    trainval_test_split_seed: int
    train_val_split_trajectory: TrainValSplitTrajectory
    repeat_id: int = 0
    quests_adapter_config: QuestsAdapterConfig | None = None
    split_id: UUID | None = None

    @field_validator("test_ratio")
    @classmethod
    def validate_test_ratio(cls, value: float) -> float:
        """Reject non-finite test ratios or values outside ``(0, 1)``.

        Parameters
        ----------
        value : float
            Candidate test set fraction.

        Returns
        -------
        float
            Validated finite test ratio strictly between 0 and 1.

        Raises
        ------
        ValueError
            If ``value`` is non-finite or ``value <= 0.0`` or ``value >= 1.0``.
        """
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise ValueError(f"test_ratio must be in (0, 1), got {value}.")
        return value

    @field_validator("repeat_id")
    @classmethod
    def validate_repeat_id(cls, value: int) -> int:
        """Reject negative repeat IDs.

        Parameters
        ----------
        value : int
            Candidate zero-based repeat index.

        Returns
        -------
        int
            Validated nonnegative repeat index.

        Raises
        ------
        ValueError
            If ``value < 0``.
        """
        if value < 0:
            raise ValueError(f"repeat_id must be non-negative, got {value}.")
        return value

    def _validate_before_identity(self, info: ValidationInfo) -> None:
        """Validate internal consistency before finalizing ``split_id``.

        Parameters
        ----------
        info : ValidationInfo
            Pydantic validation info (unused).

        Raises
        ------
        ValueError
            If ``len(test_set)`` disagrees with ``round(total * test_ratio)``,
            if any frame reference belongs to a different domain, or if train,
            validation, and test sets contain duplicate frame references.
        """
        # Check testing set size.
        references = [
            *self.train_val_split_trajectory.selected_frames,
            *self.train_val_split_trajectory.additional_trainval_frames,
            *self.test_set,
        ]
        total = len(references)
        expected_test_size = round(total * self.test_ratio)
        if len(self.test_set) != expected_test_size:
            raise ValueError(
                f"test_set size ({len(self.test_set)}) does not match "
                f"round(total * test_ratio) = {expected_test_size} "
                f"for total={total}, test_ratio={self.test_ratio}."
            )

        # Check domain consistency.
        mismatched_domains = [
            ref.identity for ref in references if ref.domain != self.domain
        ]
        if mismatched_domains:
            raise ValueError(
                f"All frame references must belong to domain {self.domain!r}; "
                f"found {mismatched_domains[:5]}."
            )

        # Check frame duplication.
        identities = [ref.identity for ref in references]
        if len(set(identities)) != len(identities):
            raise ValueError(
                "Train, val and test sets must not contain duplicate frames."
            )
