"""Resolves persisted frame references to source extxyz data,
reconstructs split datasets, and exports them deterministically."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from uuid import UUID

from ase import Atoms
from ase.io import read, write

from temper.schemas.split import SplitGroup
from temper.schemas.frame_reference import FrameReference
from temper.schemas.train_unit import TrainingUnit
from temper.utils.file_hashing import cache_dataset_hashes
from temper.utils.file_writing import atomic_text_writer
from temper.utils.defaults import (
    DEFAULT_SPLIT_RESULTS_DIR,
    DEFAULT_DATA_DIR,
)
from temper.logging import format_elapsed, progress_task

logger = logging.getLogger(__name__)


#: Dataset roles accepted in export filenames.
_ROLES: tuple[str, ...] = ("train", "validation", "test")

#: Characters kept verbatim when sanitizing identity components for filenames.
_SAFE_FILENAME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def _sanitize_component(value: str) -> str:
    """Deterministically sanitize a string into a safe filename
    component.

    Every character that is not ASCII alphanumeric, ``.``, ``_``, or
    ``-`` is replaced with ``_``. Surrounding whitespace is stripped. An
    empty or fully-unsafe input yields ``"unnamed"`` so a component
    never vanishes.

    Parameters
    ----------
    value : str
        The raw identity component (e.g. a domain or group name).

    Returns
    -------
    str
        A deterministic, filesystem-safe component.
    """
    sanitized = "".join(
        ch if ch in _SAFE_FILENAME_CHARS else "_" for ch in value.strip()
    )
    return sanitized if sanitized else "unnamed"


class FrameReferenceResolver:
    """Resolve frame references to source extxyz files and cache their
    frames as a list of ``ase.Atoms``.

    Each reference points to a frame in ``root_path / domain / filename``.
    Resolving symbolic links must keep that file inside the domain.
    Reading all the frames in an extxyz file can be expensive, so the
    resolver keeps the frames in memory until the export ends. Reuse it
    across groups in the same export. Start with a new resolver when
    the source data change.

    Parameters
    ----------
    root_path : Path | str
        Source ``root_path`` directory that contains one subdirectory per
        domain. Expanded and resolved by the constructor.

    Attributes
    ----------
    root_path : Path
        The normalized source ``root_path`` directory.
    """

    def __init__(self, root_path: Path | str) -> None:
        """Bind and validate a source root_path directory.

        Parameters
        ----------
        root_path : Path | str
            Source ``root_path`` directory that contains one subdirectory
            per domain. Always expanded and resolved by this constructor.

        Raises
        ------
        NotADirectoryError
            If ``root_path`` does not exist or is not a directory.
        """
        self._root_path: Path = Path(root_path).expanduser().resolve()
        if not self._root_path.is_dir():
            raise NotADirectoryError(
                "Source root_path must be an existing directory, got:"
                f" {self._root_path}"
            )
        #: Cache of raw frame lists keyed by resolved source file path.
        self._cache: dict[Path, list[Atoms]] = {}
        # A held-out set can be another group's cross-test. Retain its
        # atom count so that exporting that group needs no frame lookups.
        self._exported_test_splits: dict[Path, tuple[UUID | None, int]] = {}

    @property
    def root_path(self) -> Path:
        """The normalized source root_path directory.

        Returns
        -------
        Path
            Normalized root directory path.
        """
        return self._root_path

    def resolve_source_path(self, reference: FrameReference) -> Path:
        """Resolve a frame reference to its absolute source extxyz path.

        The domain must be a single, safe path component (no separators,
        no traversal, not absolute); the filename has already been
        validated as a relative, non-traversing ``.extxyz`` path by
        :class:`FrameReference`. The candidate path is resolved and
        verified to remain inside the configured domain directory.

        Parameters
        ----------
        reference : FrameReference
            The frame reference to resolve.

        Returns
        -------
        Path
            The resolved absolute source extxyz file path.

        Raises
        ------
        ValueError
            If the resolved path escapes the configured ``root_path/domain``
            boundary.
        """
        domain_dir = (self._root_path / reference.domain).resolve()
        candidate = (domain_dir / reference.filename).resolve()
        if not candidate.is_relative_to(domain_dir):
            raise ValueError(
                f"Resolved source path {candidate} escapes the configured "
                f"domain directory {domain_dir} for reference "
                f"{reference.identity}."
            )
        return candidate

    def load_raw_frames(self, path: Path) -> list[Atoms]:
        """Return the cached raw frames of a source file, reading it at
        most once.

        The file is read with ``ase.io.read(path, index=":")`` on first
        access, validated to have energy and forces labels on every
        frame, and only then cached for the lifetime of the resolver.
        The resolved path must stay within the configured source
        ``root_path``.

        Parameters
        ----------
        path : Path
            The source file path, typically produced by
            :meth:`resolve_source_path`.

        Returns
        -------
        list[Atoms]
            The raw frames of the file in file order.

        Raises
        ------
        ValueError
            If ``path`` resolves outside the configured source
            ``root_path``, or if a frame is missing energy or forces labels.
        FileNotFoundError
            If the source file does not exist.
        """
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(self._root_path):
            raise ValueError(
                f"Source path {resolved} escapes the configured source"
                f" root_path {self._root_path}."
            )
        if resolved not in self._cache:
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Source extxyz file does not exist: {resolved}"
                )
            logger.debug("Reading source extxyz file %s.", resolved)
            read_started_at = time.monotonic()
            with progress_task(
                logger,
                f"Reading source file {resolved.name!r}",
                unit="frames",
            ) as progress:
                frames = list(read(resolved, index=":"))
                progress.update(
                    completed=len(frames),
                    detail=f"source {resolved.parent.name}/{resolved.name}",
                )
            logger.debug(
                "Read %d frame(s) from %s in %s.",
                len(frames),
                resolved,
                format_elapsed(time.monotonic() - read_started_at),
            )

            # Check that all frames have energy and forces labels before caching.
            try:
                for frame in frames:
                    _ = frame.get_potential_energy()
                    _ = frame.get_forces()
            except Exception as e:
                raise ValueError(
                    f"Source file {resolved} contains a frame with missing"
                    " energy or forces labels and thus cannot be used to"
                    " train or test MLFF."
                ) from e

            self._cache[resolved] = frames

        return self._cache[resolved]


def _load_frames_with_resolver(
    references: list[FrameReference],
    resolver: FrameReferenceResolver,
) -> list[Atoms]:
    """Reconstruct frames for ordered references using a shared
    resolver.

    Each reference is resolved and bounds-checked against its source
    file, preserving reference order. Using a single resolver keeps the
    per-file read cache shared across all references of a reconstruction
    operation; returned objects may alias when references point to the
    same cached source frame.

    Parameters
    ----------
    references : list[FrameReference]
        Ordered frame references to reconstruct.
    resolver : FrameReferenceResolver
        The resolver providing safe path resolution and per-file
        caching.

    Returns
    -------
    list[Atoms]
        Labeled frames in reference order; repeated references may alias
        cached source objects.

    Raises
    ------
    FileNotFoundError
        If a referenced source file does not exist.
    IndexError
        If a reference's ``frame_index`` is out of range for its source
        file.
    ValueError
        If a referenced frame has no energy or forces labels.
    """
    frames: list[Atoms] = []
    update_interval = max(1, len(references) // 100)
    with progress_task(
        logger,
        "Resolving frame references",
        total=len(references),
        unit="frames",
    ) as progress:
        for index, reference in enumerate(references):
            source_path = resolver.resolve_source_path(reference)
            if index % update_interval == 0:
                progress.update(
                    completed=index,
                    detail=f"source {reference.domain}/{reference.filename}",
                )
            raw_frames = resolver.load_raw_frames(source_path)
            if reference.frame_index >= len(raw_frames):
                raise IndexError(
                    f"Frame reference {reference.identity} has frame_index "
                    f"{reference.frame_index} but source file {source_path} "
                    f"contains only {len(raw_frames)} frames."
                )
            raw = raw_frames[reference.frame_index]
            frames.append(raw)
        progress.update(completed=len(references))
    return frames


def load_frames_from_references(
    references: list[FrameReference],
    root_path: Path | str,
    resolver: FrameReferenceResolver | None = None,
) -> tuple[list[Atoms], FrameReferenceResolver]:
    """Reconstruct cached labeled frames for ordered references.

    Each reference is resolved to its source extxyz file under
    ``root_path``, bounds-checked against the file, and returned in
    reference order. All references share one resolver, so each source
    file is read at most once during the operation; returned objects may
    alias cached source frames and must be treated as read-only.

    Parameters
    ----------
    references : list[FrameReference]
        Ordered frame references to reconstruct.
    root_path : Path | str
        Source ``root_path`` directory beneath which each reference's
        ``domain / filename`` is located.
    resolver : FrameReferenceResolver | None, optional
        Optional resolver to use instead of constructing a new one.
        Allows for shared cache reuse when its ``root_path`` attribute
        matches the normalized ``root_path``.

    Returns
    -------
    tuple[list[Atoms], FrameReferenceResolver]
        Cached labeled frames in reference order (to be treated as
        read-only), and the resolver used to reconstruct them.

    Raises
    ------
    NotADirectoryError
        If ``root_path`` is not an existing directory.
    FileNotFoundError
        If a referenced source file does not exist.
    IndexError
        If a reference's ``frame_index`` is out of range for its source
        file.
    ValueError
        If a referenced frame has no energy or forces labels, or if a
        resolved path would escape the configured root_path/domain.
    """
    # Note: enforce identical convention of root_path with
    # resolver.root_path.
    # This ensures that the resolver's cache can be reused given the
    # same
    # root_path but with different conventions.
    root_path = Path(root_path).expanduser().resolve()
    if resolver is None or resolver.root_path != root_path:
        resolver = FrameReferenceResolver(root_path)
    return _load_frames_with_resolver(references, resolver), resolver


def load_frames_test(
    schema: SplitGroup,
    root_path: Path | str,
    resolver: FrameReferenceResolver | None = None,
) -> tuple[list[Atoms], FrameReferenceResolver]:
    """Reconstruct the labeled test set of a split schema.

    Parameters
    ----------
    schema : SplitGroup
        The persisted split result whose :attr:`~SplitGroup.test_set` is
        reconstructed.
    root_path : Path | str
        Source ``root_path`` directory beneath which each reference's
        ``domain / filename`` is located.
    resolver : FrameReferenceResolver | None, optional
        Optional resolver to use instead of constructing a new one.
        Allows for shared cache reuse when its ``root_path`` attribute
        matches the normalized ``root_path``.

    Returns
    -------
    tuple[list[Atoms], FrameReferenceResolver]
        Cached labeled test frames in schema order (to be treated as
        read-only), and the resolver used to reconstruct them.

    Raises
    ------
    NotADirectoryError
        If ``root_path`` is not an existing directory.
    FileNotFoundError
        If a referenced source file does not exist.
    IndexError
        If a reference's ``frame_index`` is out of range.
    ValueError
        If a referenced frame has no energy or forces labels.
    """
    root_path = Path(root_path).expanduser().resolve()
    if resolver is None or resolver.root_path != root_path:
        resolver = FrameReferenceResolver(root_path)
    return (
        _load_frames_with_resolver(list(schema.test_set), resolver),
        resolver,
    )


def load_frames_train_validation(
    schema: SplitGroup,
    requested_size_index: int,
    root_path: Path | str,
    resolver: FrameReferenceResolver | None = None,
) -> tuple[list[Atoms], list[Atoms], FrameReferenceResolver]:
    """Reconstruct the training and validation sets at a requested size
    index.

    The training set is the prefix of the trajectory's
    :attr:`TrainValSplitTrajectory.selected_frames` of length
    ``requested_train_sizes[requested_size_index]``; validation is the
    remaining selected suffix followed by
    ``additional_trainval_frames``. Both sets share one resolver, so
    each source file is read at most once during the operation.

    Parameters
    ----------
    schema : SplitGroup
        The persisted split result.
    requested_size_index : int
        Index among the trajectory's requested training sizes.
    root_path : Path | str
        Source ``root_path`` directory beneath which each reference's
        ``domain / filename`` resolves.
    resolver : FrameReferenceResolver | None, optional
        Optional resolver to use instead of constructing a new one.
        Allows for shared cache reuse when its ``root_path`` attribute
        matches the normalized ``root_path``.

    Returns
    -------
    tuple[list[Atoms], list[Atoms], FrameReferenceResolver]
        ``(train, validation)`` labeled frames; frames may alias the
        resolver's cached source objects and must be treated as
        read-only; followed by the resolver used to reconstruct them.

    Raises
    ------
    NotADirectoryError
        If ``root_path`` is not an existing directory.
    FileNotFoundError
        If a referenced source file does not exist.
    IndexError
        If ``requested_size_index`` or a reference's ``frame_index`` is
        out of range.
    ValueError
        If a referenced frame has no energy or forces labels, or if a
        resolved path escapes the configured root_path/domain.
    """
    trajectory = schema.train_val_split_trajectory
    train_references = trajectory.get_train_set(requested_size_index)
    validation_references = trajectory.get_val_set(requested_size_index)
    root_path = Path(root_path).expanduser().resolve()
    if resolver is None or resolver.root_path != root_path:
        resolver = FrameReferenceResolver(root_path)
    train = _load_frames_with_resolver(train_references, resolver)
    validation = _load_frames_with_resolver(validation_references, resolver)
    return train, validation, resolver


######
# Utilities to export files.
######


def build_export_filename(
    domain: str,
    group_name: str,
    grouping_strategy: str | None,
    method: str,
    role: str,
    structure_count: int,
    repeat_id: int,
) -> str:
    """Build the deterministic, safe filename for an exported extxyz
    file.

    The filename has the form::

        <domain>__<strategy>__<group_name>__<method>__<role>__n<count>__repeat<repeat_id>.extxyz

    Each identity component is sanitized deterministically (see
    :func:`_sanitize_component`); ``role`` is one of ``"train"``,
    ``"validation"``, or ``"test"``; and ``count`` is the number of
    structures the file contains. For the ``"train"`` role the structure
    count equals the training size. When ``grouping_strategy`` is None
    or empty it is replaced by ``"unknown_grouping"``.

    Parameters
    ----------
    domain : str
        Data domain name.
    group_name : str
        Group name.
    grouping_strategy : str | None
        Grouping strategy name, or None/empty if not represented by the
        schema.
    method : str
        Splitting method name.
    role : str
        Dataset role, one of ``"train"``, ``"validation"``, ``"test"``.
    structure_count : int
        Number of structures the file contains.
    repeat_id : int
        The id among repeated splits.

    Returns
    -------
    str
        The deterministic export filename including the ``.extxyz``
        suffix.

    Raises
    ------
    ValueError
        If ``role`` is not one of the supported roles, if
        ``structure_count`` is negative, or if ``repeat_id`` is negative.
    """
    if role not in _ROLES:
        raise ValueError(f"role must be one of {list(_ROLES)}, got {role!r}.")
    if (
        isinstance(structure_count, bool)
        or not isinstance(structure_count, int)
        or structure_count < 0
    ):
        raise ValueError(
            f"structure_count must be nonnegative, got {structure_count}."
        )
    if (
        isinstance(repeat_id, bool)
        or not isinstance(repeat_id, int)
        or repeat_id < 0
    ):
        raise ValueError(
            f"repeat_id must be nonnegative, got {repeat_id!r}."
        )
    strategy = grouping_strategy if grouping_strategy else "unknown_grouping"
    stem = "__".join(
        [
            _sanitize_component(domain),
            _sanitize_component(strategy),
            _sanitize_component(group_name),
            _sanitize_component(method),
            role,
            f"n{structure_count}",
            f"repeat{repeat_id}",
        ]
    )
    return f"{stem}.extxyz"


def _write_atoms_list_to_extxyz(
    dest_path: Path | str,
    atoms_list: list[Atoms],
) -> None:
    """Atomically write ``atoms_list`` to ``dest_path`` as a single
    extxyz file.

    Frames are streamed through :func:`atomic_text_writer` (flushed and
    synchronized via ``fsync`` before atomic replacement), so an
    interrupted write does not leave a partial target. Existing targets
    are intentionally replaced; export callers should treat the output
    directory as a generated-artifact directory.

    Parameters
    ----------
    dest_path : Path | str
        Destination file path for the extxyz artifact.
    atoms_list : list[Atoms]
        Ordered ASE ``Atoms`` structures to write.

    Raises
    ------
    OSError
        If the temporary file cannot be created, written, synchronized,
        or atomically replaced.
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    logger.debug(
        "Writing %d frame(s) to generated extxyz artifact %s.",
        len(atoms_list),
        dest_path,
    )
    write_started_at = time.monotonic()
    with progress_task(
        logger,
        f"Writing dataset {dest_path.name!r}",
        total=len(atoms_list),
        unit="frames",
    ) as progress:
        with atomic_text_writer(dest_path) as handle:
            write(handle, atoms_list, format="extxyz")
        progress.update(completed=len(atoms_list))
    logger.debug(
        "Published generated extxyz artifact %s in %s.",
        dest_path,
        format_elapsed(time.monotonic() - write_started_at),
    )


def write_atoms_list_to_extxyz(
    atoms_list: list[Atoms],
    domain: str,
    group_name: str,
    grouping_strategy: str | None,
    method: str,
    role: str,
    repeat_id: int,
    output_dir: Path | str,
) -> Path:
    """Write a labeled frame list to one deterministic extxyz file.

    Builds the deterministic filename (see
    :func:`build_export_filename`) and atomically replaces the generated
    artifact in ``output_dir``.

    Parameters
    ----------
    atoms_list : list[Atoms]
        Labeled frames to export. Must not be empty.
    domain : str
        Data domain name (filename identity).
    group_name : str
        Group name (filename identity).
    grouping_strategy : str | None
        Grouping strategy name (filename identity).
    method : str
        Splitting method name (filename identity).
    role : str
        Dataset role (filename identity), ``'train'``, ``'validation'``
        or ``'test'``.
    repeat_id : int
        Index among repeated splits for the same group.
    output_dir : Path | str
        Output directory; created if missing. Existing generated
        artifacts are replaced atomically.

    Returns
    -------
    Path
        The written file path.

    Raises
    ------
    ValueError
        If ``atoms_list`` is empty.
    """
    if not atoms_list:
        raise ValueError(
            f"Cannot export an empty {role} set: ASE extxyz semantics for an "
            "empty frame list are undefined."
        )
    filename = build_export_filename(
        domain=domain,
        group_name=group_name,
        grouping_strategy=grouping_strategy,
        method=method,
        role=role,
        structure_count=len(atoms_list),
        repeat_id=repeat_id,
    )
    target = Path(output_dir) / filename
    _write_atoms_list_to_extxyz(target, atoms_list)
    return target


def write_all_sets_in_split_group_to_extxyz(
    split_group: SplitGroup,
    root_path: Path | str = DEFAULT_DATA_DIR,
    output_path: Path | str = DEFAULT_SPLIT_RESULTS_DIR,
    write_validation: bool = False,
    write_extra_tests: bool = True,
    all_split_groups: list[SplitGroup] | None = None,
    resolver: FrameReferenceResolver | None = None,
    create_zeroshot_unit: bool = True,
) -> tuple[list[TrainingUnit], FrameReferenceResolver]:
    """Export benchmark datasets and build their persisted data units.

    Extra testing sets from other groups will also be written if
    required. Fine-tuning units reference the exported training
    checkpoints. One zero-shot unit is appended by default and
    references only the already exported shared test datasets.

    Parameters
    ----------
    split_group : SplitGroup
        The split group to export.
    root_path : Path | str
        Source root_path directory beneath which each reference's
        ``domain / filename`` resolves. Defaults to
        ``DEFAULT_DATA_DIR``. See ``temper.utils.defaults``.
    output_path : Path | str
        Output directory; created if missing. Existing generated
        artifacts are replaced atomically. Defaults to
        ``DEFAULT_SPLIT_RESULTS_DIR``. See ``temper.utils.defaults``.
        Files will be written into each domain subfolder under
        ``output_path``.
    write_validation : bool, optional
        Whether to export non-empty validation sets at every checkpoint.
        Defaults to ``False``. Returned units have val_set=None when
        validation export is disabled or the corresponding validation
        set is empty.
    write_extra_tests : bool, optional
        Whether to export extra testing sets from other groups. Defaults
        to ``True``. Extra tests are written beside other test files in
        the domain directory below output_path and reused across units.
    all_split_groups : list[SplitGroup] | None, optional
        All split groups in the same domain. Required if
        ``write_extra_tests`` is ``True``. Used to retrieve data of
        extra tests from.
    resolver : FrameReferenceResolver | None
        Optional resolver to use instead of the default. Allows for
        shared cache reuse. Will not reuse if not provided or its
        ``root_path`` attribute does not match the provided
        ``root_path`` after expanduser and resolve.
    create_zeroshot_unit : bool, optional
        Whether to append a zero-shot ``TrainingUnit``. This controls
        only schema construction and never writes an additional dataset
        file. Defaults to ``True``.

    Returns
    -------
    tuple[list[TrainingUnit], FrameReferenceResolver]
        The fine-tuning units in checkpoint order, followed by the
        optional zero-shot unit, and the resolver used to load the
        frames. The resolver's internal cache may be reused to avoid
        repeated loading. Unit construction calculates SHA-256 hashes of
        the exported dataset bytes before finalizing each unit's identity.
        Shared files are hashed once within this export operation.

    Raises
    ------
    ValueError
        If ``write_extra_tests`` is ``True`` but ``all_split_groups`` is
        ``None``.
    OSError
        If exported files cannot be written or read for content hashing.
    """
    root_path = Path(root_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    domain = split_group.domain
    domain_output_dir = output_path / domain

    if write_extra_tests and (all_split_groups is None):
        raise ValueError(
            "all_split_groups must be provided if write_extra_tests is True."
        )

    # Smaller training sets are prefixes of the same selection. Only
    # resolve the remaining frames when a validation file needs them.
    trajectory = split_group.train_val_split_trajectory
    references = list(trajectory.selected_frames)
    if write_validation:
        references.extend(trajectory.additional_trainval_frames)
    frames, resolver = load_frames_from_references(references, root_path, resolver)
    train_files: list[str] = []
    val_files: list[str | None] = []
    for size in trajectory.requested_train_sizes:
        train = write_atoms_list_to_extxyz(
            atoms_list=frames[:size],
            domain=domain,
            group_name=split_group.group_name,
            grouping_strategy=split_group.grouping_strategy,
            method=trajectory.method,
            role="train",
            repeat_id=split_group.repeat_id,
            output_dir=domain_output_dir,
        )
        train_files.append(train.name)
        validation = None
        if write_validation and size < len(frames):
            validation = write_atoms_list_to_extxyz(
                atoms_list=frames[size:],
                domain=domain,
                group_name=split_group.group_name,
                grouping_strategy=split_group.grouping_strategy,
                method=trajectory.method,
                role="validation",
                repeat_id=split_group.repeat_id,
                output_dir=domain_output_dir,
            ).name
        val_files.append(validation)

    groups = [split_group]
    if write_extra_tests and all_split_groups is not None:
        groups.extend(
            group for group in all_split_groups
            if group.domain == domain
            and group.grouping_strategy == split_group.grouping_strategy
            and group.group_name in split_group.extra_tested_groups
            and group.repeat_id == split_group.repeat_id
            and group.train_val_split_trajectory.method == trajectory.method
        )
    test_groups: dict[str, str] = {}
    test_n_frames = test_n_atoms = 0
    for group in groups:
        test_n_frames += len(group.test_set)
        filename = build_export_filename(
            domain=domain,
            group_name=group.group_name,
            grouping_strategy=group.grouping_strategy,
            method=trajectory.method,
            role="test",
            structure_count=len(group.test_set),
            repeat_id=group.repeat_id,
        )
        test_groups[filename] = group.group_name
        path = (domain_output_dir / filename).resolve()
        # An earlier run can have used this filename for different frames.
        # Reuse only a test set written for this split during this export.
        saved = resolver._exported_test_splits.get(path)
        if saved is not None and saved[0] == group.split_id and path.is_file():
            test_n_atoms += saved[1]
            continue
        test, resolver = load_frames_test(group, root_path, resolver=resolver)
        atom_count = sum(map(len, test))
        test_n_atoms += atom_count
        write_atoms_list_to_extxyz(
            atoms_list=test,
            domain=domain,
            group_name=group.group_name,
            grouping_strategy=group.grouping_strategy,
            method=trajectory.method,
            role="test",
            repeat_id=group.repeat_id,
            output_dir=domain_output_dir,
        )
        resolver._exported_test_splits[path] = group.split_id, atom_count

    sizes = list(trajectory.requested_train_sizes)
    if create_zeroshot_unit:
        sizes.append(0)
    training_units: list[TrainingUnit] = []
    with cache_dataset_hashes():
        for i, size in enumerate(sizes):
            val_file = val_files[i] if size else None
            training_units.append(
                TrainingUnit(
                    train_set=train_files[i] if size else None,
                    val_set=val_file,
                    test_sets=tuple(test_groups),
                    test_set_group_names=test_groups,
                    required_metric_names=split_group.required_metric_names,
                    root_path=output_path,
                    domain=domain,
                    group_name=split_group.group_name,
                    grouping_strategy=split_group.grouping_strategy,
                    method=trajectory.method,
                    repeat_id=split_group.repeat_id,
                    train_n_frames=size,
                    val_n_frames=len(frames) - size if val_file else 0,
                    test_n_frames=test_n_frames,
                    train_n_atoms=sum(map(len, frames[:size])),
                    val_n_atoms=sum(map(len, frames[size:])) if val_file else 0,
                    test_n_atoms=test_n_atoms,
                    split_id=split_group.split_id,
                )
            )
    return training_units, resolver


__all__ = [
    "FrameReferenceResolver",
    "build_export_filename",
    "load_frames_from_references",
    "load_frames_test",
    "load_frames_train_validation",
    "write_atoms_list_to_extxyz",
    "write_all_sets_in_split_group_to_extxyz",
]
