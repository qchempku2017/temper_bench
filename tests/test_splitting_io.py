"""Tests for safe reference reconstruction and deterministic extxyz exports."""

from __future__ import annotations

from pathlib import Path

import pytest
from ase.io import read, write

from conftest import make_frame
from temper.schemas.split import SplitGroup, TrainValSplitTrajectory
from temper.schemas.entropy import EntropyProfilePoint, EntropyProfile
from temper.schemas.frame_reference import FrameReference
from temper.utils.file_hashing import file_sha256
from temper.splitting.io import (
    FrameReferenceResolver,
    build_export_filename,
    load_frames_from_references,
    write_all_sets_in_split_group_to_extxyz,
)


def _refs() -> list[FrameReference]:
    return [
        FrameReference(
            domain="demo", filename="frames.extxyz", frame_index=index
        )
        for index in range(10)
    ]


def _split_group() -> SplitGroup:
    refs = _refs()
    return SplitGroup(
        required_metric_names=(),
        domain="demo",
        grouping_strategy="all",
        group_name="main",
        test_set=refs[8:],
        extra_tested_groups=[],
        test_ratio=0.2,
        trainval_test_split_seed=1,
        repeat_id=0,
        train_val_split_trajectory=TrainValSplitTrajectory(
            method="random",
            seed=2,
            requested_train_sizes=[2, 4],
            selected_frames=refs[:4],
            additional_trainval_frames=refs[4:8],
            entropy_profile=EntropyProfile(
                points=[
                    EntropyProfilePoint(
                        training_size=1,
                        cumulative_entropy=1.0,
                        information_gain=1.0,
                    ),
                    EntropyProfilePoint(
                        training_size=4,
                        cumulative_entropy=2.0,
                        information_gain=1.0,
                    ),
                ]
            ),
        ),
    )


def _other_split_group() -> SplitGroup:
    refs = [
        FrameReference(
            domain="demo", filename="other.extxyz", frame_index=index
        )
        for index in range(10)
    ]
    return SplitGroup(
        required_metric_names=(),
        domain="demo",
        grouping_strategy="all",
        group_name="other",
        test_set=refs[8:],
        extra_tested_groups=[],
        test_ratio=0.2,
        trainval_test_split_seed=1,
        repeat_id=0,
        train_val_split_trajectory=TrainValSplitTrajectory(
            method="random",
            seed=2,
            requested_train_sizes=[2, 4],
            selected_frames=refs[:4],
            additional_trainval_frames=refs[4:8],
        ),
    )


def test_resolver_cache_preserves_reference_order_and_rejects_escapes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "demo"
    source.mkdir()
    filename = source / "frames.extxyz"
    write(
        filename,
        [make_frame("H", -1.0, "first"), make_frame("He", -2.0, "second")],
        format="extxyz",
    )
    import temper.splitting.io as io_module

    original_read = io_module.read
    calls: list[Path] = []

    def counted_read(path: Path, index: str):
        calls.append(Path(path))
        return original_read(path, index=index)

    monkeypatch.setattr(io_module, "read", counted_read)
    refs = [
        FrameReference(domain="demo", filename="frames.extxyz", frame_index=1),
        FrameReference(domain="demo", filename="frames.extxyz", frame_index=0),
    ]
    frames, resolver = load_frames_from_references(refs, tmp_path)
    assert isinstance(resolver, FrameReferenceResolver)
    again, same_resolver = load_frames_from_references(
        refs, tmp_path, resolver
    )
    assert [frame.info["dataset_tag"] for frame in frames] == [
        "second",
        "first",
    ]
    assert [frame.info["dataset_tag"] for frame in again] == [
        "second",
        "first",
    ]
    assert same_resolver is resolver
    assert calls == [
        filename.resolve()
    ]  # Same file should have been cached and not read twice.
    with pytest.raises(ValueError, match="single path component"):
        FrameReference(
            domain="../outside", filename="frames.extxyz", frame_index=0
        )


def test_export_resolves_only_the_frames_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export two nested training sizes without looking up unused frames.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for ten source frames and the exported files.
    monkeypatch : pytest.MonkeyPatch
        Records each request for a source frame.
    """
    source = tmp_path / "source" / "demo"
    source.mkdir(parents=True)
    write(source / "frames.extxyz", [
        make_frame("H", -float(i), str(i)) for i in range(10)
    ])
    resolved: list[int] = []
    resolve = FrameReferenceResolver.resolve_source_path

    def track(self: FrameReferenceResolver, reference: FrameReference) -> Path:
        """Record the frame index and keep the original path checks."""
        resolved.append(reference.frame_index)
        return resolve(self, reference)

    monkeypatch.setattr(FrameReferenceResolver, "resolve_source_path", track)
    write_all_sets_in_split_group_to_extxyz(
        _split_group(), root_path=source.parent, output_path=tmp_path / "out",
        write_validation=False, write_extra_tests=False,
    )
    assert sorted(resolved) == [0, 1, 2, 3, 8, 9]


def test_export_writes_exact_named_train_validation_and_test_sets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export named datasets and hash shared files once during unit creation.

    Parameters
    ----------
    tmp_path : Path
        Isolated source and export directories.
    monkeypatch : pytest.MonkeyPatch
        Counts file hashes while the exporter constructs training units.
    """
    hashed_paths: list[Path] = []

    def counted_hash(path: str | Path) -> str:
        hashed_paths.append(Path(path))
        return file_sha256(path)

    monkeypatch.setattr("temper.schemas.train_unit.file_sha256", counted_hash)
    source = tmp_path / "source" / "demo"
    source.mkdir(parents=True)
    symbols = ["H", "He2", "Li3", "Be4", "B5", "C6", "N7", "O8", "F9", "Ne10"]
    write(
        source / "frames.extxyz",
        [
            make_frame(symbol, -float(index), str(index))
            for index, symbol in enumerate(symbols)
        ],
        format="extxyz",
    )
    output = tmp_path / "out"
    split_group = _split_group()
    split_group.required_metric_names = ("force_errors",)
    units, resolver = write_all_sets_in_split_group_to_extxyz(
        split_group,
        root_path=source.parent,
        output_path=output,
        write_validation=True,
        write_extra_tests=False,
    )
    assert len(units) == 3
    assert all(unit.required_metric_names == ("force_errors",) for unit in units)
    expected_paths = {
        unit.resolve_local_dataset_path(name)
        for unit in units
        for name in (*unit.test_sets, unit.train_set, unit.val_set)
        if name is not None
    }
    assert set(hashed_paths) == expected_paths
    assert len(hashed_paths) == len(expected_paths)
    for unit in units:
        assert unit.dataset_sha256 == {
            name: file_sha256(unit.resolve_local_dataset_path(name))
            for name in (*unit.test_sets, unit.train_set, unit.val_set)
            if name is not None
        }
    assert [unit.unit_type for unit in units] == [
        "finetune",
        "finetune",
        "zeroshot",
    ]
    assert all(unit.split_id == split_group.split_id for unit in units)
    assert len({unit.training_unit_id for unit in units}) == 3
    assert [
        (unit.train_n_frames, unit.val_n_frames, unit.test_n_frames)
        for unit in units
    ] == [(2, 6, 2), (4, 4, 2), (0, 0, 2)]
    assert [
        (unit.train_n_atoms, unit.val_n_atoms, unit.test_n_atoms)
        for unit in units
    ] == [(3, 33, 19), (10, 26, 19), (0, 0, 19)]
    finetune_units = units[:-1]
    zeroshot_unit = units[-1]
    assert zeroshot_unit.train_set is None
    assert zeroshot_unit.val_set is None
    assert all(unit.test_sets == units[0].test_sets for unit in units)
    assert all(unit.test_n_frames == units[0].test_n_frames for unit in units)
    assert all(unit.test_n_atoms == units[0].test_n_atoms for unit in units)
    assert [
        len(read(output / unit.domain / unit.train_set, index=":"))
        for unit in finetune_units
        if unit.train_set is not None
    ] == [2, 4]
    assert [
        len(read(output / unit.domain / unit.val_set, index=":"))
        for unit in finetune_units
        if unit.val_set
    ] == [6, 4]
    assert (
        len(read(output / units[0].domain / units[0].test_sets[0], index=":"))
        == 2
    )
    assert all(
        "__n" in filename and filename.endswith(".extxyz")
        for unit in units
        for filename in unit.test_sets
    )
    assert all(
        "__n" in unit.train_set and unit.train_set.endswith(".extxyz")
        for unit in finetune_units
        if unit.train_set is not None
    )
    assert resolver.root_path == source.parent.resolve()
    assert (
        build_export_filename("d /", "g", None, "random", "train", 2, 3)
        == "d____unknown_grouping__g__random__train__n2__repeat3.extxyz"
    )
    with pytest.raises(ValueError, match="role"):
        build_export_filename("d", "g", "s", "m", "other", 1, 0)


def test_export_includes_cross_tests_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Export cross-group test files only when requested.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Records source reads and exports without changing their results.
    tmp_path : Path
        Temporary source and split-output directories.
    """
    source = tmp_path / "source" / "demo"
    source.mkdir(parents=True)
    for filename, symbols in (("frames.extxyz", "H"), ("other.extxyz", "He2")):
        write(
            source / filename,
            [
                make_frame(symbols, -float(index), f"{filename}-{index}")
                for index in range(10)
            ],
            format="extxyz",
        )
    main = _split_group().model_copy(update={"extra_tested_groups": ["other"]})
    other = _other_split_group()

    without_extra, _ = write_all_sets_in_split_group_to_extxyz(
        main,
        root_path=source.parent,
        output_path=tmp_path / "without-extra",
        write_extra_tests=False,
    )
    assert all(len(unit.test_sets) == 1 for unit in without_extra)
    assert all(unit.val_set is None for unit in without_extra)
    assert all(
        unit.val_n_frames == 0 and unit.val_n_atoms == 0
        for unit in without_extra
    )
    assert all(
        unit.test_n_frames == 2 and unit.test_n_atoms == 2
        for unit in without_extra
    )

    with_extra_output = tmp_path / "with-extra"
    _, shared_resolver = write_all_sets_in_split_group_to_extxyz(
        other,
        root_path=source.parent,
        output_path=with_extra_output,
        write_extra_tests=False,
    )
    import temper.splitting.io as io_module

    original_write = io_module.write_atoms_list_to_extxyz
    original_read = io_module.read
    written_groups: list[str] = []
    read_paths: list[Path] = []

    def tracked_write(*args, **kwargs):
        written_groups.append(kwargs["group_name"])
        return original_write(*args, **kwargs)

    def tracked_read(path, *args, **kwargs):
        read_paths.append(Path(path).resolve())
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(io_module, "write_atoms_list_to_extxyz", tracked_write)
    monkeypatch.setattr(io_module, "read", tracked_read)
    # The second group already supplied its test set and atom count.
    resolve = FrameReferenceResolver.resolve_source_path
    requested: list[str] = []

    def remember_source(self: FrameReferenceResolver, reference: FrameReference) -> Path:
        """Record which sources are needed for the second export."""
        requested.append(reference.filename)
        return resolve(self, reference)

    monkeypatch.setattr(FrameReferenceResolver, "resolve_source_path", remember_source)
    with_extra, _ = write_all_sets_in_split_group_to_extxyz(
        main,
        root_path=source.parent,
        output_path=with_extra_output,
        write_extra_tests=True,
        all_split_groups=[main, other],
        resolver=shared_resolver,
    )
    assert "other.extxyz" not in requested
    for unit in with_extra:
        assert [unit.test_set_group_names[name] for name in unit.test_sets] == [
            main.group_name, other.group_name,
        ]
    assert all(len(unit.test_sets) == 2 for unit in with_extra)
    assert all(
        unit.test_n_frames == 4 and unit.test_n_atoms == 6
        for unit in with_extra
    )
    assert any("__other__" in filename for filename in with_extra[0].test_sets)
    assert with_extra[-1].unit_type == "zeroshot"
    assert with_extra[-1].test_sets == with_extra[0].test_sets
    assert with_extra[-1].test_n_frames == with_extra[0].test_n_frames
    assert with_extra[-1].test_n_atoms == with_extra[0].test_n_atoms
    assert (
        "other" not in written_groups
    )  # Reuse the test file already written for the other group.
    assert all(
        not path.is_relative_to(with_extra_output.resolve())
        for path in read_paths
    )
    assert all(
        (tmp_path / "with-extra" / "demo" / filename).is_file()
        for filename in with_extra[0].test_sets
    )


def test_zeroshot_toggle_changes_only_returned_schema_objects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source" / "demo"
    source.mkdir(parents=True)
    write(
        source / "frames.extxyz",
        [make_frame("H", -float(index), str(index)) for index in range(10)],
        format="extxyz",
    )
    import temper.splitting.io as io_module

    original_write = io_module.write_atoms_list_to_extxyz
    written_roles: list[str] = []

    def tracked_write(*args, **kwargs):
        written_roles.append(kwargs["role"])
        return original_write(*args, **kwargs)

    monkeypatch.setattr(io_module, "write_atoms_list_to_extxyz", tracked_write)
    with_zeroshot_output = tmp_path / "with-zeroshot"
    with_zeroshot, _ = write_all_sets_in_split_group_to_extxyz(
        _split_group(),
        root_path=source.parent,
        output_path=with_zeroshot_output,
        write_extra_tests=False,
    )
    with_zeroshot_writes = tuple(written_roles)
    written_roles.clear()

    without_zeroshot_output = tmp_path / "without-zeroshot"
    without_zeroshot, _ = write_all_sets_in_split_group_to_extxyz(
        _split_group(),
        root_path=source.parent,
        output_path=without_zeroshot_output,
        write_extra_tests=False,
        create_zeroshot_unit=False,
    )

    assert [unit.unit_type for unit in with_zeroshot] == [
        "finetune",
        "finetune",
        "zeroshot",
    ]
    assert [unit.unit_type for unit in without_zeroshot] == [
        "finetune",
        "finetune",
    ]
    assert [unit.training_unit_id for unit in without_zeroshot] == [
        unit.training_unit_id for unit in with_zeroshot[:-1]
    ]
    assert (
        tuple(written_roles)
        == with_zeroshot_writes
        == (
            "train",
            "train",
            "test",
        )
    )
    assert sorted(
        path.name for path in with_zeroshot_output.rglob("*.extxyz")
    ) == sorted(
        path.name for path in without_zeroshot_output.rglob("*.extxyz")
    )


def test_resolver_does_not_cache_unlabeled_source_files(tmp_path: Path) -> None:
    from ase import Atoms

    source = tmp_path / "demo"
    source.mkdir()
    unlabeled = source / "unlabeled.extxyz"
    write(unlabeled, [Atoms("H", positions=[[0.0, 0.0, 0.0]])], format="extxyz")

    resolver = FrameReferenceResolver(tmp_path)
    with pytest.raises(ValueError, match="missing energy or forces"):
        resolver.load_raw_frames(unlabeled)
    with pytest.raises(ValueError, match="missing energy or forces"):
        resolver.load_raw_frames(unlabeled)


def test_export_overwrites_stale_cross_tests_filters_method_and_checks_repeat_id(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="repeat_id"):
        build_export_filename("demo", "g", "all", "random", "test", 1, -1)

    source = tmp_path / "source" / "demo"
    source.mkdir(parents=True)
    for filename, symbols in (("frames.extxyz", "H"), ("other.extxyz", "He2")):
        write(
            source / filename,
            [
                make_frame(symbols, -float(index), f"{filename}-{index}")
                for index in range(10)
            ],
            format="extxyz",
        )

    main = _split_group().model_copy(update={"extra_tested_groups": ["other"]})
    other_random = _other_split_group()
    other_quests = other_random.model_copy(
        update={
            "train_val_split_trajectory": other_random.train_val_split_trajectory.model_copy(
                update={"method": "quests"}
            )
        }
    )

    output = tmp_path / "out"
    stale_name = build_export_filename(
        domain="demo",
        group_name="other",
        grouping_strategy="all",
        method="random",
        role="test",
        structure_count=len(other_random.test_set),
        repeat_id=0,
    )
    stale_path = output / "demo" / stale_name
    stale_path.parent.mkdir(parents=True)
    write(
        stale_path,
        [make_frame("Li", -99.0, "stale"), make_frame("Li", -98.0, "stale2")],
        format="extxyz",
    )
    stale_hash = file_sha256(stale_path)

    units, _ = write_all_sets_in_split_group_to_extxyz(
        main,
        root_path=source.parent,
        output_path=output,
        write_extra_tests=True,
        all_split_groups=[main, other_random, other_quests],
    )
    # Method filter excludes other_quests; stale cross-test file was overwritten.
    assert len(units[0].test_sets) == 2
    assert stale_name in units[0].test_sets
    fresh_hash = file_sha256(stale_path)
    assert fresh_hash != stale_hash
    assert units[0].dataset_sha256[stale_name] == fresh_hash
