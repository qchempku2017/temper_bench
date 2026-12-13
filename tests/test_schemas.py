"""Focused tests for persisted schemas and metadata discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar, Self
from uuid import UUID

import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from pydantic import ValidationError, ValidationInfo, model_validator

from temper.schemas.group import GroupedDomain
from temper.schemas.base import ManagedIdentityModel, MSONableModel
from temper.schemas.info import InfoEntry, load_info_entries_from_datadir
from temper.schemas.split import (
    SplitGroup,
    TrainValSplitTrajectory,
)
from temper.schemas.entropy import EntropyProfilePoint, EntropyProfile
from temper.schemas.frame_reference import FrameReference
from temper.schemas.train_unit import TrainingUnit
from atoms_helpers import (
    check_atoms_has_stress,
    check_atoms_have_other_properties,
)
from temper.utils.file_paths import validate_relative_extxyz_path


_LABELED_EXTXYZ = b"1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=0\nH 0 0 0 0 0 0\n"


def required_info(filename: str = "sample.extxyz") -> dict:
    return {
        "name": "sample",
        "source": "unit-test",
        "domain": "domain",
        "filename": filename,
        "system_type": ["molecule"],
    }


def references() -> list[FrameReference]:
    return [
        FrameReference(
            domain="domain", filename="sample.extxyz", frame_index=i
        )
        for i in range(4)
    ]


class NestedIdentitySource(MSONableModel):
    selected: int
    ignored: int = 0


class DeclarativeIdentityModel(ManagedIdentityModel):
    _IDENTITY_FIELD_NAME: ClassVar[str] = "record_id"
    _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "name",
        "nested.selected",
        "must_be_positive",
    )
    _IDENTITY_NAMESPACE: ClassVar[UUID] = UUID(
        "86ff3ebd-664c-59af-bf36-36a30fe49d63"
    )
    _IDENTITY_SCHEMA: ClassVar[str] = "temper.test-record.v1"
    _IDENTITY_LABEL: ClassVar[str] = "test record"

    name: str
    nested: NestedIdentitySource
    must_be_positive: int
    record_id: UUID | None = None

    def _validate_before_identity(self, info: ValidationInfo) -> None:
        if self.must_be_positive <= 0:
            raise ValueError("must_be_positive must be positive")


def test_json_models_round_trip_without_data_loss(tmp_path: Path) -> None:
    info = InfoEntry(**required_info(), description="deterministic")
    refs = references()
    trajectory = TrainValSplitTrajectory(
        method="random",
        seed=7,
        requested_train_sizes=[1, 2],
        selected_frames=refs[:2],
        additional_trainval_frames=[refs[2]],
        entropy_profile=EntropyProfile(
            points=[
                EntropyProfilePoint(
                    training_size=1,
                    cumulative_entropy=-1.0,
                    information_gain=-0.2,
                )
            ]
        ),
    )
    split = SplitGroup(
        required_metric_names=(),
        domain="domain",
        grouping_strategy="all",
        group_name="all",
        test_set=[refs[3]],
        extra_tested_groups=[],
        test_ratio=0.25,
        trainval_test_split_seed=9,
        train_val_split_trajectory=trajectory,
    )
    grouped = GroupedDomain(
        domain="domain",
        info_entries=[info],
        grouping_strategy="all",
        groups={"all": ["sample.extxyz"]},
    )

    for model in (info, refs[0], trajectory, split, grouped):
        path = tmp_path / f"{type(model).__name__}.json"
        model.to_json_file(path)
        assert type(model).from_json_file(path) == model
        assert json.loads(path.read_text(encoding="utf-8")) == model.to_dict()
        assert type(model).from_dict(model.to_dict()) == model
        if isinstance(model, SplitGroup):
            serialized = json.loads(path.read_text(encoding="utf-8"))
            assert serialized["split_id"] == str(model.split_id)


@pytest.mark.parametrize("failure", ["validation", "write"])
def test_json_file_write_failure_preserves_previous_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Keep the saved model intact when validation or writing fails.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for the JSON file and its parent directories.
    monkeypatch : pytest.MonkeyPatch
        Replaces the final file replacement to simulate an interrupted write.
    failure : {'validation', 'write'}
        Failure to trigger after saving the initial model.
    """
    import temper.utils.file_writing as file_writing

    model = FrameReference(domain="domain", filename="frames.extxyz", frame_index=0)
    path = tmp_path / "nested" / "frame.json"
    model.to_json_file(path)
    original = path.read_bytes()
    if failure == "validation":
        model.frame_index = -1
        expected_error = ValueError
    else:
        def fail_replace(source: str, destination: Path) -> None:
            raise OSError("Interrupted replacement")

        monkeypatch.setattr(file_writing.os, "replace", fail_replace)
        expected_error = OSError
    with pytest.raises(expected_error):
        model.to_json_file(path)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]
    assert FrameReference.from_json_file(path).frame_index == 0


def test_atom_property_helpers_validate_and_report_common_properties() -> None:
    valid = Atoms("H")
    valid.calc = SinglePointCalculator(
        valid, energy=0.0, forces=[[0, 0, 0]], stress=[0] * 6, dipole=[1, 0, 0]
    )
    valid.info["label"] = "common"
    second = valid.copy()
    second.calc = SinglePointCalculator(
        second,
        energy=1.0,
        forces=[[0, 0, 0]],
        stress=[0] * 6,
        dipole=[0, 0, 0],
    )
    second.info["label"] = "common"
    second.info["only_second"] = True

    assert check_atoms_has_stress([valid, second]) is True
    assert check_atoms_have_other_properties([valid, second]) == [
        "dipole",
        "label",
    ]
    assert check_atoms_have_other_properties([second]) == [
        "dipole",
        "label",
        "only_second",
    ]

    missing_stress = Atoms("H")
    missing_stress.calc = SinglePointCalculator(
        missing_stress, energy=0.0, forces=[[0, 0, 0]]
    )
    with pytest.warns(UserWarning, match="Stress information is missing"):
        assert check_atoms_has_stress(missing_stress) is False

    missing_energy = Atoms("H")
    missing_energy.calc = SinglePointCalculator(
        missing_energy, forces=[[0, 0, 0]]
    )
    with pytest.raises(ValueError, match="missing energy"):
        check_atoms_has_stress(missing_energy)


@pytest.mark.parametrize("path", ["file.extxyz", "subdir/file.extxyz"])
def test_relative_extxyz_paths_are_accepted(path: str) -> None:
    assert validate_relative_extxyz_path(path) == path


@pytest.mark.parametrize(
    "path", ["../file.extxyz", "/file.extxyz", "file.xyz"]
)
def test_relative_extxyz_paths_reject_unsafe_or_wrong_suffix(
    path: str,
) -> None:
    with pytest.raises(ValueError):
        validate_relative_extxyz_path(path)
    with pytest.raises(TypeError):
        validate_relative_extxyz_path(3)  # type: ignore[arg-type]


def test_info_entry_discovers_extxyz_metadata_and_rejects_overrides(
    extxyz_domain: Path,
) -> None:
    with pytest.warns(UserWarning, match="Missing optional fields"):
        entry = InfoEntry.from_extxyz(
            extxyz_domain / "alpha_t_300_run.extxyz",
            source="unit-test",
            system_type=["molecule"],
        )

    assert entry.name == "alpha_t_300_run"
    assert entry.domain == "demo_domain"
    assert entry.num_systems == 1
    assert entry.num_frames_per_system == [2]
    assert entry.num_atoms_per_system == [2]
    assert entry.formulas == ["H2"]
    assert entry.has_stress is True
    assert entry.has_other_properties == ["dataset_tag"]

    with pytest.raises(
        ValueError,
        match=(
            r"Cannot override automatically detected metadata fields:"
            r" \['num_systems'\]"
        ),
    ):
        InfoEntry.from_extxyz(
            extxyz_domain / "alpha_t_300_run.extxyz",
            source="unit-test",
            system_type=["molecule"],
            num_systems=99,
        )


def test_info_loading_orders_files_and_checks_metadata_count(
    extxyz_domain: Path, metadata_payload: dict
) -> None:
    (extxyz_domain / "metadata.json").write_text(
        json.dumps(metadata_payload), encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="Missing optional fields"):
        entries = load_info_entries_from_datadir(extxyz_domain)
    assert [entry.filename for entry in entries] == [
        "alpha_t_300_run.extxyz",
        "beta_t_600_run.extxyz",
    ]

    (extxyz_domain / "metadata.json").write_text(
        json.dumps({"info": metadata_payload["info"][:1]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Number of data files"):
        load_info_entries_from_datadir(extxyz_domain)


def test_info_entry_requires_provenance_and_warns_for_optional() -> None:
    incomplete = required_info()
    incomplete["source"] = ""
    with pytest.raises(ValidationError, match="Missing required fields"):
        InfoEntry(**incomplete)
    with pytest.warns(UserWarning, match="Missing optional fields"):
        assert InfoEntry(**required_info()).name == "sample"


def test_grouped_domain_frame_references_and_filenames() -> None:
    first = InfoEntry(
        **required_info("first.extxyz"), num_frames_per_system=[2, 1]
    )
    second_data = required_info("second.extxyz")
    second_data["name"] = "second"
    second = InfoEntry(**second_data, num_frames_per_system=[1])
    with pytest.warns(UserWarning, match="Missing optional fields"):
        grouped = GroupedDomain(
            domain="domain",
            info_entries=[first, second],
            grouping_strategy="as_specified",
            groups={"mixed": ["first.extxyz", "second.extxyz"]},
        )
    assert [
        ref.identity
        for ref in grouped.load_frame_references_in_groups()["mixed"]
    ] == [
        ("domain", "first.extxyz", 0),
        ("domain", "first.extxyz", 1),
        ("domain", "first.extxyz", 2),
        ("domain", "second.extxyz", 0),
    ]
    with pytest.raises(ValidationError, match="extension"):
        GroupedDomain(
            domain="domain",
            info_entries=[],
            grouping_strategy="all",
            groups={"bad": ["not-extxyz.xyz"]},
        )
    with pytest.raises(ValidationError, match="not present in info_entries"):
        GroupedDomain(
            domain="domain",
            info_entries=[first],
            grouping_strategy="all",
            groups={"missing": ["second.extxyz"]},
        )
    with pytest.raises(ValidationError, match="occurs more than once"):
        GroupedDomain(
            domain="domain",
            info_entries=[first],
            grouping_strategy="all",
            groups={"one": ["first.extxyz"], "two": ["first.extxyz"]},
        )
    with pytest.raises(ValidationError, match="occurs more than once"):
        GroupedDomain(
            domain="domain",
            info_entries=[first],
            grouping_strategy="all",
            groups={"one": ["first.extxyz", "first.extxyz"]},
        )


def test_split_schemas_provide_nested_sets_and_reject_invalid_partitions(
    tmp_path: Path,
) -> None:
    refs = references()
    trajectory = TrainValSplitTrajectory(
        method="random",
        seed=4,
        requested_train_sizes=[1, 2],
        selected_frames=refs[:3],
        additional_trainval_frames=[],
    )
    assert trajectory.get_train_set(1) == refs[:2]
    assert trajectory.get_val_set(1) == refs[2:3]
    valid = SplitGroup(
        required_metric_names=(),
        domain="domain",
        grouping_strategy="all",
        group_name="all",
        test_set=[refs[3]],
        extra_tested_groups=[],
        test_ratio=0.25,
        trainval_test_split_seed=1,
        train_val_split_trajectory=trajectory,
    )
    assert valid.repeat_id == 0

    with pytest.raises(ValidationError, match="duplicate frames"):
        TrainValSplitTrajectory(
            method="random",
            seed=4,
            requested_train_sizes=[1],
            selected_frames=[refs[0], refs[0]],
        )
    with pytest.raises(ValidationError, match="test_set size"):
        SplitGroup(
            required_metric_names=(),
            domain="domain",
            grouping_strategy="all",
            group_name="all",
            test_set=[],
            extra_tested_groups=[],
            test_ratio=0.25,
            trainval_test_split_seed=1,
            train_val_split_trajectory=trajectory,
        )
    with pytest.raises(ValidationError, match="strictly increasing"):
        EntropyProfile(
            points=[
                EntropyProfilePoint(
                    training_size=2, cumulative_entropy=0, information_gain=0
                ),
                EntropyProfilePoint(
                    training_size=1, cumulative_entropy=0, information_gain=0
                ),
            ]
        )
    infinite = EntropyProfilePoint(
        training_size=1,
        cumulative_entropy=float("inf"),
        information_gain=float("inf"),
    )
    assert (
        infinite.cumulative_entropy
        == infinite.information_gain
        == float("inf")
    )
    infinite_profile_path = tmp_path / "infinite-entropy-profile.json"
    EntropyProfile(points=[infinite]).to_json_file(infinite_profile_path)
    restored_infinite_profile = EntropyProfile.from_json_file(infinite_profile_path)
    assert restored_infinite_profile.points[0] == infinite
    with pytest.raises(ValidationError, match="must not be NaN"):
        EntropyProfilePoint(
            training_size=1,
            cumulative_entropy=float("nan"),
            information_gain=0.0,
        )


def test_split_identity_is_deterministic_and_tracks_split_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = references()
    trajectory = TrainValSplitTrajectory(
        method="random",
        seed=4,
        requested_train_sizes=[1, 2],
        selected_frames=refs[:3],
        additional_trainval_frames=[],
    )
    split = SplitGroup(
        required_metric_names=(),
        domain="domain",
        grouping_strategy="all",
        group_name="all",
        test_set=[refs[3]],
        extra_tested_groups=["beta", "alpha"],
        test_ratio=0.25,
        trainval_test_split_seed=1,
        train_val_split_trajectory=trajectory,
    )

    reconstructed = SplitGroup.model_validate(split.model_dump())
    reordered_cross_tests = split.model_copy(
        update={"extra_tested_groups": ["alpha", "beta"]}
    )
    different_seed = split.model_copy(update={"trainval_test_split_seed": 2})

    assert "split_id" in SplitGroup.model_fields
    assert split.split_id.version == 5
    assert split.split_id == UUID("fd4abd13-6d6c-5013-af25-9ba8fb61ef1f")
    assert reconstructed.split_id == split.split_id
    assert reordered_cross_tests.split_id == split.split_id
    assert different_seed.split_id != split.split_id

    original_id = split.split_id
    split.trainval_test_split_seed = 2
    assert split.split_id != original_id
    changed_id = split.split_id
    with pytest.raises(ValidationError, match="test_ratio"):
        split.test_ratio = 0
    assert split.test_ratio == 0.25
    assert split.split_id == changed_id

    with pytest.raises(AttributeError, match="system-managed"):
        split.split_id = original_id
    with pytest.raises(AttributeError):
        split.test_set.append(refs[0])  # type: ignore[attr-defined]

    before_membership_change = split.split_id
    split.test_set = [
        FrameReference(
            domain="domain",
            filename="sample.extxyz",
            frame_index=4,
        )
    ]
    assert isinstance(split.test_set, tuple)
    assert split.split_id != before_membership_change

    before_entropy_change = split.split_id
    split.train_val_split_trajectory = trajectory.model_copy(
        update={
            "entropy_profile": EntropyProfile(
                points=[
                    EntropyProfilePoint(
                        training_size=1,
                        cumulative_entropy=1.0,
                        information_gain=1.0,
                    )
                ]
            )
        }
    )
    assert split.split_id == before_entropy_change

    serialized = split.model_dump(mode="json")
    serialized["split_id"] = str(original_id)
    with pytest.raises(ValidationError, match="does not match split contents"):
        SplitGroup.model_validate(serialized)

    stored_id = split.split_id

    def unexpected_recomputation(_: SplitGroup) -> UUID:
        raise AssertionError("stored split_id should be reused")

    monkeypatch.setattr(
        SplitGroup, "_compute_identity", unexpected_recomputation
    )
    assert split.split_id == stored_id
    assert split.model_dump(mode="json")["split_id"] == str(stored_id)


def test_training_unit_validates_files_identity_updates_and_movable_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "sets"
    domain_root = root / "domain"
    domain_root.mkdir(parents=True)
    for name in ("train.extxyz", "val.extxyz", "test.extxyz"):
        (domain_root / name).write_bytes(_LABELED_EXTXYZ)
    split_id = UUID("70f7b0c5-1894-5964-8e7c-89454fb0f52a")
    unit = TrainingUnit(
        required_metric_names=(),
        domain="domain",
        grouping_strategy="all",
        group_name="all",
        method="random",
        repeat_id=0,
        train_n_frames=1,
        val_n_frames=1,
        test_n_frames=1,
        train_n_atoms=2,
        val_n_atoms=3,
        test_n_atoms=4,
        split_id=split_id,
        train_set="train.extxyz",
        val_set="val.extxyz",
        test_set_group_names={"test.extxyz": "all"},
        test_sets=["test.extxyz"],
        root_path=root,
    )
    zeroshot_unit = TrainingUnit(
        required_metric_names=(),
        domain="domain",
        grouping_strategy="all",
        group_name="all",
        method="random",
        repeat_id=0,
        train_n_frames=0,
        val_n_frames=0,
        test_n_frames=1,
        train_n_atoms=0,
        val_n_atoms=0,
        test_n_atoms=4,
        split_id=split_id,
        train_set=None,
        val_set=None,
        test_set_group_names={"test.extxyz": "all"},
        test_sets=["test.extxyz"],
        root_path=root,
    )
    original_training_unit_id = unit.training_unit_id
    assert "training_unit_id" in TrainingUnit.model_fields
    assert "unit_type" not in TrainingUnit.model_fields
    assert TrainingUnit._IDENTITY_SCHEMA == "temper.training-unit.v1"
    assert unit.unit_type == "finetune"
    assert zeroshot_unit.unit_type == "zeroshot"
    assert "unit_type" not in unit.model_dump()
    assert unit.training_unit_id.version == 5
    assert unit.training_unit_id == UUID(
        "1557cfea-f2dc-534f-99e5-54a3a90c309c"
    )
    assert zeroshot_unit.training_unit_id != unit.training_unit_id
    unit.train_n_frames = 2
    assert unit.train_n_frames == 2
    assert unit.training_unit_id != original_training_unit_id
    updated_training_unit_id = unit.training_unit_id
    with pytest.raises(ValidationError):
        unit.train_n_frames = 0
    assert unit.train_n_frames == 2
    assert unit.training_unit_id == updated_training_unit_id
    with pytest.raises(ValidationError, match="train_n_atoms"):
        unit.model_copy(update={"train_n_atoms": 0})
    for derived_metric in (
        "val_n_frames",
        "test_n_frames",
        "train_n_atoms",
        "val_n_atoms",
        "test_n_atoms",
    ):
        changed_metric = unit.model_copy(
            update={derived_metric: getattr(unit, derived_metric) + 1}
        )
        assert changed_metric.training_unit_id == unit.training_unit_id
    with pytest.raises(AttributeError, match="system-managed"):
        unit.training_unit_id = original_training_unit_id
    with pytest.raises(AttributeError):
        unit.test_sets.append("other.extxyz")  # type: ignore[attr-defined]
    moved_root = tmp_path / "moved"
    moved_domain_root = moved_root / "domain"
    moved_domain_root.mkdir(parents=True)
    for name in ("train.extxyz", "val.extxyz", "test.extxyz"):
        (moved_domain_root / name).write_bytes(_LABELED_EXTXYZ)
    unit.root_path = moved_root
    assert unit.root_path == moved_root
    assert unit.training_unit_id == updated_training_unit_id
    zeroshot_id = zeroshot_unit.training_unit_id
    zeroshot_unit.root_path = moved_root
    assert zeroshot_unit.training_unit_id == zeroshot_id

    manifest = tmp_path / "training_unit.json"
    unit.to_json_file(manifest)
    serialized = json.loads(manifest.read_text(encoding="utf-8"))
    assert serialized["split_id"] == str(split_id)
    assert serialized["training_unit_id"] == str(updated_training_unit_id)
    assert "unit_type" not in serialized
    loaded = TrainingUnit.from_json_file(manifest)
    assert loaded.split_id == split_id
    assert loaded.training_unit_id == updated_training_unit_id
    assert loaded.unit_type == "finetune"

    zeroshot_manifest = tmp_path / "zeroshot_training_unit.json"
    zeroshot_unit.to_json_file(zeroshot_manifest)
    assert "unit_type" not in json.loads(
        zeroshot_manifest.read_text(encoding="utf-8")
    )
    loaded_zeroshot = TrainingUnit.from_json_file(zeroshot_manifest)
    assert loaded_zeroshot.unit_type == "zeroshot"
    assert loaded_zeroshot.training_unit_id == zeroshot_id

    other_split = unit.model_copy(
        update={"split_id": UUID("fcb30cc1-5e4c-5bb4-9c08-e932938b3c50")}
    )
    assert other_split.training_unit_id != unit.training_unit_id

    parentless_unit = TrainingUnit(
        required_metric_names=(),
        domain="domain",
        grouping_strategy="all",
        group_name="all",
        method="random",
        repeat_id=0,
        train_n_frames=1,
        val_n_frames=1,
        test_n_frames=1,
        train_n_atoms=2,
        val_n_atoms=3,
        test_n_atoms=4,
        train_set="train.extxyz",
        val_set="val.extxyz",
        test_set_group_names={"test.extxyz": "all"},
        test_sets=["test.extxyz"],
        root_path=moved_root,
    )
    assert parentless_unit.split_id is None
    parentless_payload = parentless_unit.model_dump()
    parentless_payload.pop("training_unit_id")
    assert (
        TrainingUnit.model_validate(parentless_payload).training_unit_id
        == parentless_unit.training_unit_id
    )

    v1_payload = parentless_unit.model_dump()
    for metric in (
        "train_n_frames",
        "val_n_frames",
        "test_n_frames",
        "train_n_atoms",
        "val_n_atoms",
        "test_n_atoms",
    ):
        v1_payload.pop(metric)
    v1_payload["n_train"] = 1
    v1_payload.pop("training_unit_id")
    with pytest.raises(ValidationError):
        TrainingUnit.model_validate(v1_payload)

    tampered_payload = unit.model_dump(mode="json")
    tampered_payload["train_n_frames"] = 3
    with pytest.raises(
        ValidationError, match="does not match training-unit contents"
    ):
        TrainingUnit.model_validate(tampered_payload)
    with pytest.raises(FileNotFoundError, match="missing.extxyz"):
        TrainingUnit(
            required_metric_names=(),
            domain="domain",
            grouping_strategy="all",
            group_name="all",
            method="random",
            repeat_id=0,
            train_n_frames=1,
            val_n_frames=0,
            test_n_frames=0,
            train_n_atoms=1,
            val_n_atoms=0,
            test_n_atoms=0,
            train_set="missing.extxyz",
            test_sets=[],
            test_set_group_names={},
            root_path=root,
        ).resolve_local_dataset_path("missing.extxyz")

    converted = TrainingUnit.model_validate(
        unit.model_dump(exclude={"training_unit_id", "dataset_sha256"}) | {
            "dataset_stress": {"test.extxyz": False},
            "train_set": None,
            "val_set": None,
            "train_n_frames": 0,
            "val_n_frames": 0,
            "train_n_atoms": 0,
            "val_n_atoms": 0,
        }
    )
    assert converted.unit_type == "zeroshot"
    assert converted.training_unit_id != unit.training_unit_id

    stored_id = unit.training_unit_id

    def unexpected_recomputation(_: TrainingUnit) -> UUID:
        raise AssertionError("stored training_unit_id should be reused")

    monkeypatch.setattr(
        TrainingUnit,
        "_compute_identity",
        unexpected_recomputation,
    )
    assert unit.training_unit_id == stored_id
    assert unit.model_dump(mode="json")["training_unit_id"] == str(stored_id)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"train_set": "train.extxyz", "train_n_atoms": 1},
            "train_n_frames",
        ),
        (
            {"train_set": "train.extxyz", "train_n_frames": 1},
            "train_n_atoms",
        ),
        ({"train_n_frames": 1}, "train_n_frames"),
        ({"train_n_atoms": 1}, "train_n_atoms"),
        ({"val_set": "val.extxyz"}, "validation set"),
        ({"val_n_frames": 1}, "val_n_frames"),
        ({"val_n_atoms": 1}, "val_n_atoms"),
    ],
)
def test_training_unit_rejects_inconsistent_dataset_shapes(
    updates: dict[str, object],
    message: str,
    tmp_path: Path,
) -> None:
    domain_root = tmp_path / "domain"
    domain_root.mkdir()
    for name in ("train.extxyz", "val.extxyz", "test.extxyz"):
        (domain_root / name).write_bytes(_LABELED_EXTXYZ)
    data: dict[str, object] = {
        "domain": "domain",
        "grouping_strategy": "all",
        "group_name": "all",
        "method": "random",
        "repeat_id": 0,
        "train_n_frames": 0,
        "val_n_frames": 0,
        "test_n_frames": 1,
        "train_n_atoms": 0,
        "val_n_atoms": 0,
        "test_n_atoms": 1,
        "train_set": None,
        "val_set": None,
        "test_sets": ["test.extxyz"],
        "required_metric_names": (),
        "test_set_group_names": {"test.extxyz": "all"},
        "root_path": tmp_path,
    }
    data.update(updates)

    with pytest.raises(ValidationError, match=message):
        TrainingUnit(**data)


def test_training_unit_checks_every_referenced_dataset_file(
    tmp_path: Path,
) -> None:
    domain_root = tmp_path / "domain"
    domain_root.mkdir()
    for name in ("train.extxyz", "val.xyz", "test.extxyz", "test.xyz"):
        (domain_root / name).write_bytes(_LABELED_EXTXYZ)
    base = {
        "domain": "domain",
        "grouping_strategy": "all",
        "group_name": "all",
        "method": "random",
        "repeat_id": 0,
        "train_n_frames": 0,
        "val_n_frames": 0,
        "test_n_frames": 1,
        "train_n_atoms": 0,
        "val_n_atoms": 0,
        "test_n_atoms": 1,
        "train_set": None,
        "val_set": None,
        "test_sets": ["test.extxyz"],
        "required_metric_names": (),
        "test_set_group_names": {"test.extxyz": "all"},
        "root_path": tmp_path,
    }

    assert TrainingUnit(**base).unit_type == "zeroshot"
    with pytest.raises(FileNotFoundError, match="missing.extxyz"):
        TrainingUnit(
            **(base | {"test_sets": ["test.extxyz", "missing.extxyz"]})
        ).resolve_local_dataset_path("missing.extxyz")
    with pytest.raises(ValidationError, match="extension"):
        TrainingUnit(**(base | {"test_sets": ["test.xyz"]}))
    with pytest.raises(ValidationError, match="extension"):
        TrainingUnit(
            **(
                base
                | {
                    "train_set": "train.extxyz",
                    "train_n_frames": 1,
                    "train_n_atoms": 1,
                    "val_set": "val.xyz",
                }
            )
        )


def test_managed_identity_declaration_and_validation_hook() -> None:
    record = DeclarativeIdentityModel(
        name="alpha",
        nested=NestedIdentitySource(selected=1, ignored=10),
        must_be_positive=1,
    )

    assert "_identity_payload" not in DeclarativeIdentityModel.__dict__
    assert (
        "_finalize_managed_identity" not in DeclarativeIdentityModel.__dict__
    )
    assert record._identity_payload() == {
        "identity_schema": "temper.test-record.v1",
        "name": "alpha",
        "nested": {"selected": 1},
        "must_be_positive": 1,
    }
    assert record.model_dump()["record_id"] == str(record.record_id)

    original_id = record.record_id
    record.nested = NestedIdentitySource(selected=1, ignored=20)
    assert record.record_id == original_id
    record.nested = NestedIdentitySource(selected=2, ignored=20)
    assert record.record_id != original_id

    valid_id = record.record_id
    with pytest.raises(ValidationError, match="must_be_positive"):
        record.must_be_positive = 0
    assert record.must_be_positive == 1
    assert record.record_id == valid_id

    with pytest.raises(ValidationError, match="must_be_positive"):
        DeclarativeIdentityModel(
            name="invalid",
            nested=NestedIdentitySource(selected=1),
            must_be_positive=0,
        )


def test_managed_identity_rejects_invalid_developer_configuration() -> None:
    with pytest.raises(TypeError, match="missing model field 'missing'"):

        class MissingIdentitySource(ManagedIdentityModel):
            _IDENTITY_FIELD_NAME: ClassVar[str] = "record_id"
            _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("missing",)
            _IDENTITY_NAMESPACE: ClassVar[UUID] = UUID(
                "cc8f743e-8371-5780-8b24-c11fb4d93510"
            )
            _IDENTITY_SCHEMA: ClassVar[str] = "temper.invalid-record.v1"
            _IDENTITY_LABEL: ClassVar[str] = "invalid record"

            value: int
            record_id: UUID | None = None

    with pytest.raises(TypeError, match="_validate_before_identity"):

        class InvalidAfterValidator(ManagedIdentityModel):
            _IDENTITY_FIELD_NAME: ClassVar[str] = "record_id"
            _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("value",)
            _IDENTITY_NAMESPACE: ClassVar[UUID] = UUID(
                "bc7f0ca1-c4b5-52b1-863e-b3179b20984f"
            )
            _IDENTITY_SCHEMA: ClassVar[str] = "temper.invalid-record.v1"
            _IDENTITY_LABEL: ClassVar[str] = "invalid record"

            value: int
            record_id: UUID | None = None

            @model_validator(mode="after")
            def validate_value(self) -> Self:
                return self


def test_schema_package_exports_and_identity_subclass_type_error() -> None:
    import temper.schemas as schemas

    for name in (
        "FrameReference",
        "InfoEntry",
        "SplitConfig",
        "TrainValSplitTrajectory",
        "EntropyProfile",
        "EntropyProfilePoint",
        "QuestsAdapterConfig",
        "MSONableModel",
        "ManagedIdentityModel",
    ):
        assert name in schemas.__all__
        assert getattr(schemas, name) is not None

    with pytest.raises(TypeError, match="_IDENTITY_FIELD_NAME"):

        class MissingIdentityMetadata(ManagedIdentityModel):
            value: int


def test_schema_validation_tightenings_across_info_group_split_and_mlff() -> (
    None
):
    from temper.schemas.metrics import ErrorStatistics
    from temper.schemas.mlff_experiment_result import (
        MLFFEvaluationManifest,
        MLFFExperimentManifest,
    )
    from temper.schemas.mlff_spec import (
        MLFFImplementation,
        PretrainedMLFFSpec,
    )
    from temper.schemas.mlff_train_bundle import MLFFBundleFiles
    from temper.schemas.planes import FramePlanes
    from temper.schemas.split import SplitConfig

    # FrameReference rejects unsafe path components in domain.
    with pytest.raises(ValidationError, match="single path component"):
        FrameReference(domain="../escape", filename="a.extxyz", frame_index=0)

    # InfoEntry rejects whitespace-only strings and duplicate/blank metrics;
    # subsurface does not trigger surface_force_errors.
    with pytest.raises(ValidationError, match="Missing required fields"):
        InfoEntry(**(required_info() | {"name": "   "}))
    with pytest.raises(ValidationError, match="duplicate"):
        InfoEntry(
            **(
                required_info()
                | {"required_metric_names": ("force_errors", "force_errors")}
            )
        )
    subsurface = InfoEntry(
        **(required_info() | {"system_type": ["subsurface_bulk"]})
    )
    assert "surface_force_errors" not in subsurface.resolved_metric_names
    surface = InfoEntry(**(required_info() | {"system_type": ["Si_Surface"]}))
    assert "surface_force_errors" in surface.resolved_metric_names

    # GroupedDomain rejects empty groups, duplicate info filenames, and invalid cross-tests.
    info = InfoEntry(**required_info("one.extxyz"))
    with pytest.raises(ValidationError, match="groups must not be empty"):
        GroupedDomain(
            domain="domain",
            info_entries=[info],
            grouping_strategy="all",
            groups={},
        )
    with pytest.raises(ValidationError, match="duplicate filenames"):
        GroupedDomain(
            domain="domain",
            info_entries=[info, info],
            grouping_strategy="all",
            groups={"all": ["one.extxyz"]},
        )
    with pytest.raises(ValidationError, match="unknown target group"):
        GroupedDomain(
            domain="domain",
            info_entries=[info],
            grouping_strategy="all",
            groups={"all": ["one.extxyz"]},
            specify_cross_tests={"all": ["nonexistent"]},
        )

    # SplitConfig default seed works and invalid bounds are rejected.
    default_cfg = SplitConfig()
    assert 0 <= default_cfg.seed < 2**32
    with pytest.raises(ValidationError):
        SplitConfig(split_repeats=0)
    with pytest.raises(ValidationError):
        SplitConfig(test_ratio=float("nan"))
    with pytest.raises(ValidationError):
        SplitConfig(requested_train_ratios=[])

    # Evaluation and experiment manifest consistency.
    digest = "a" * 64
    eval_base = {
        "dataset_role": "test",
        "source_group_name": "all",
        "dataset_id": "t0",
        "source_filename": "in.extxyz",
        "source_domain": "domain",
        "execution_input_path": "testing_inputs/in.extxyz",
        "prediction_path": "testing_outputs/out.npz",
        "reference_sha256": digest,
        "requested_properties": ("energy", "forces"),
        "units": {"energy": "eV", "forces": "eV/A"},
    }
    with pytest.raises(ValidationError, match="prediction checksum"):
        MLFFEvaluationManifest(
            **(eval_base | {"status": "pending", "prediction_sha256": digest})
        )
    with pytest.raises(ValidationError, match="wall_time_seconds"):
        MLFFEvaluationManifest(
            **(eval_base | {"status": "pending", "wall_time_seconds": 1.0})
        )
    with pytest.raises(ValidationError, match="training_status"):
        MLFFExperimentManifest(
            status="completed",
            bundle_sha256=digest,
            training_status="failed",
            evaluation_manifests=(
                MLFFEvaluationManifest(
                    **(
                        eval_base
                        | {"status": "completed", "prediction_sha256": digest}
                    )
                ),
            ),
        )

    # MLFFBundleFiles enforces matching test keys and unique output paths.
    with pytest.raises(ValidationError, match="same test dataset keys"):
        MLFFBundleFiles(
            pretrained_model="pretrained/model.pt",
            training_output_files={"log": "train.log"},
            test_input_files={"t0": "in0.extxyz"},
            test_output_files={"t1": "out1.npz"},
        )
    with pytest.raises(ValidationError, match="unique"):
        MLFFBundleFiles(
            pretrained_model="pretrained/model.pt",
            training_output_files={"log": "dup.npz"},
            test_input_files={"t0": "in0.extxyz"},
            test_output_files={"t0": "dup.npz"},
        )

    # MLFFImplementation / PretrainedMLFFSpec reject whitespace / empty artifacts.
    with pytest.raises(ValidationError, match="blank"):
        MLFFImplementation(name="   ", version="1.0")
    with pytest.raises(ValidationError, match="must not be empty"):
        PretrainedMLFFSpec(name="demo", version="1.0", artifacts={})

    # FramePlanes and metric models reject extra keys and invalid plane geometry.
    with pytest.raises(ValidationError):
        FramePlanes(
            normal=(0.0, 0.0, 0.0),
            offsets_angstrom=(1.0,),
        )
    with pytest.raises(ValidationError):
        FramePlanes(
            normal=(1.0, 0.0, 0.0),
            offsets_angstrom=(),
        )
    with pytest.raises(ValidationError):
        ErrorStatistics(
            rmse=0.1,
            mae=0.1,
            max_abs=0.2,
            count=1,
            extra_field=123,  # type: ignore[call-arg]
        )
