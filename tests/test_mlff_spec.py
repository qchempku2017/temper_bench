"""Tests for the deliberately small MLFF specification API."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

from pydantic import ValidationError

import temper.mlff as mlff
from temper.mlff.spec_builders import (
    DPA4CSpecBuilder,
    DPA4SpecBuilder,
    MACESpecBuilder,
    NEP89SpecBuilder,
    mlff_spec_builder_factory,
)
from temper.schemas.artifact import LocalArtifactRef
from temper.schemas.mlff_spec import (
    MLFFImplementation,
    MLFFSpec,
    PretrainedMLFFSpec,
)
from temper.utils.file_paths import validate_submit_relative_path

FAMILIES = ("dpa4", "dpa4c", "mattersim", "mace", "sevennet", "nep89")


def test_mlff_root_does_not_reexport_builders_or_schemas() -> None:
    assert not hasattr(mlff, "ORBSpecBuilder")
    assert not hasattr(mlff, "MLFFType")
    assert not hasattr(mlff, "MLFFBundleLayout")
    assert not hasattr(mlff, "mlff_spec_builder_factory")
    assert not hasattr(mlff, "MACESpecBuilder")
    assert not hasattr(mlff, "MLFFTrainBundle")
    assert mlff_spec_builder_factory("mace") is MACESpecBuilder


@pytest.mark.parametrize("family", FAMILIES)
def test_each_builder_records_fixed_implementations(
    family: str,
    mlff_spec_factory,
) -> None:
    spec = mlff_spec_factory(family)
    assert spec.mlff_type == family
    assert spec.training_parameters is not None
    assert all(
        set(type(item).model_fields) == {"name", "version", "kind"}
        for item in spec.implementations
    )


def test_model_paths_are_adjustable_and_content_addressed(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.model"
    second = tmp_path / "second.model"
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    one = MACESpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=first.parent,
        model_filename=first.name,
    ).build()
    two = MACESpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=second.parent,
        model_filename=second.name,
    ).build()

    assert one.pretrained_model.artifacts["model"].path == first
    assert one.mlff_spec_id == two.mlff_spec_id

    second.write_bytes(b"different")
    changed = MACESpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=second.parent,
        model_filename=second.name,
    ).build()
    assert changed.mlff_spec_id != one.mlff_spec_id


def test_explicit_model_paths_cover_every_family(
    monkeypatch, tmp_path: Path
) -> None:
    root = tmp_path / "pretrained_models"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    specs = []
    for family in FAMILIES:
        filename = family + ".weights"
        (root / filename).write_bytes(family.encode())
        specs.append(
            mlff_spec_builder_factory(family)(
                model_name=family,
                model_version="test-release",
                model_filename=filename,
            ).build()
        )
    assert [spec.mlff_type for spec in specs] == list(FAMILIES)


def test_mlff_directory_defaults_are_read_from_environment(
    monkeypatch,
) -> None:
    import temper.utils.defaults as defaults

    with monkeypatch.context() as environment:
        environment.setenv(
            "DEFAULT_MLFF_TESTING_INPUTS_DIR", "inputs/datasets"
        )
        environment.setenv("DEFAULT_MLFF_TESTING_OUTPUTS_DIR", "results")
        reloaded = importlib.reload(defaults)
        assert reloaded.DEFAULT_MLFF_TESTING_INPUTS_DIR == "inputs/datasets"
        assert reloaded.DEFAULT_MLFF_TESTING_OUTPUTS_DIR == "results"
    importlib.reload(defaults)


def test_mlff_directory_defaults_reject_unsafe_environment(
    monkeypatch,
) -> None:
    import temper.utils.defaults as defaults

    with monkeypatch.context() as environment:
        environment.setenv("DEFAULT_MLFF_MODELS_DIR", "../outside")
        with pytest.raises(ValueError, match="normalized relative"):
            importlib.reload(defaults)
    importlib.reload(defaults)


def test_none_means_zeroshot_and_empty_dict_enables_defaults(
    tmp_path: Path,
) -> None:
    model = tmp_path / "mace.model"
    model.write_bytes(b"mace")
    zero = MACESpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=model.parent,
        model_filename=model.name,
    ).build()
    fine = MACESpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=model.parent,
        model_filename=model.name,
        training_parameters={},
    ).build()

    assert zero.training_parameters is None
    assert fine.training_parameters is not None
    assert fine.training_parameters["max_num_epochs"] == 100


@pytest.mark.parametrize(
    ("family", "epoch_key"),
    (
        ("dpa4", "numb_epoch"),
        ("dpa4c", "numb_epoch"),
        ("mattersim", "epochs"),
        ("mace", "max_num_epochs"),
        ("sevennet", "epoch"),
        ("nep89", "epoch"),
    ),
)
def test_family_epoch_defaults(
    family: str,
    epoch_key: str,
    mlff_spec_factory,
) -> None:
    spec = mlff_spec_factory(family)
    assert spec.training_parameters[epoch_key] == {
        "dpa4": 60,
        "mattersim": 200,
    }.get(family, 100)


def test_early_stopping_is_disabled_for_exact_epoch_runs(
    mlff_spec_factory,
) -> None:
    mace = mlff_spec_factory("mace", training_parameters={"max_num_epochs": 7})
    mattersim = mlff_spec_factory(
        "mattersim", training_parameters={"epochs": 7}
    )
    nep = mlff_spec_factory("nep89", training_parameters={"epoch": 7})

    assert mace.training_parameters["patience"] == 8
    assert mattersim.training_parameters["early_stop_patience"] == 8
    assert nep.training_parameters["early_stop"] == 0


@pytest.mark.parametrize(
    ("family", "parameters", "message"),
    (
        ("dpa4", {"numb_steps": 10}, "numb_epoch"),
        ("dpa4", {"num_epochs": 10}, "numb_epoch"),
        ("mace", {"patience": 2}, "managed"),
        ("mattersim", {"early_stop_patience": 2}, "managed"),
        ("nep89", {"generation": 10}, "GPUMD/SNES"),
        ("nep89", {"cutoff": "6 5"}, "architecture"),
        ("nep89", {"early_stop": 2}, "must be 0"),
    ),
)
def test_managed_training_controls_reject_conflicting_overrides(
    family: str,
    parameters: dict,
    message: str,
    mlff_spec_factory,
) -> None:
    with pytest.raises(ValueError, match=message):
        mlff_spec_factory(family, training_parameters=parameters)


@pytest.mark.parametrize(
    ("family", "epoch_key"),
    (
        ("dpa4", "numb_epoch"),
        ("mattersim", "epochs"),
        ("mace", "max_num_epochs"),
        ("sevennet", "epoch"),
        ("nep89", "epoch"),
    ),
)
def test_epoch_counts_must_be_positive_integers(
    family: str,
    epoch_key: str,
    mlff_spec_factory,
) -> None:
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            mlff_spec_factory(family, training_parameters={epoch_key: invalid})


def test_nep_uses_torchnep_only_for_finetuning(mlff_spec_factory) -> None:
    fine = mlff_spec_factory("nep89")
    zero = mlff_spec_factory("nep89", with_training=False)

    assert set(fine.pretrained_model.artifacts) == {"model"}
    assert {item.name for item in fine.implementations} == {
        "torchnep",
        "gpumd",
        "calorine",
    }
    assert {item.name for item in zero.implementations} == {
        "gpumd",
        "calorine",
    }
    assert (
        "pretrained_restart_path"
        not in inspect.signature(NEP89SpecBuilder).parameters
    )


def test_nep_defaults_match_torchnep_1_0_2(mlff_spec_factory) -> None:
    assert mlff_spec_factory("nep89").training_parameters == {
        "run_seed": 42,
        "epoch": 100,
        "batch": 32,
        "lr": 0.01,
        "stop_lr": 1e-6,
        "lambda_e": 0.01,
        "lambda_f": 1.0,
        "lambda_v": 0.01,
        "max_grad_norm": 10.0,
        "lr_scheduler": "plateau",
        "scheduler_patience": 15,
        "early_stop": 0,
        "scheduler_factor": 0.7,
        "stage2": 0,
        "stage2_lr": 1e-3,
        "stage2_lambda_e": 1.0,
        "stage2_lambda_f": 0.05,
        "stage2_lambda_v": 0.1,
        "weight_decay": 1e-4,
    }


def test_parameter_dictionaries_are_plain_and_mutable(
    mlff_spec_factory,
) -> None:
    spec = mlff_spec_factory(
        "mace",
        training_parameters={"custom": {"values": [1, 2]}},
        testing_parameters={"default_dtype": "float32"},
    )
    assert isinstance(spec.training_parameters, dict)
    assert isinstance(spec.testing_parameters, dict)
    spec.training_parameters["custom"]["values"].append(3)
    spec.testing_parameters["default_dtype"] = "float64"
    assert spec.training_parameters["custom"]["values"] == [1, 2, 3]


def test_schema_and_monty_round_trip(
    tmp_path: Path, mlff_spec_factory
) -> None:
    spec = mlff_spec_factory("nep89")
    path = tmp_path / "spec.json"
    spec.to_json_file(path)
    assert MLFFSpec.from_json_file(path) == spec
    assert MLFFSpec.from_dict(spec.to_dict()) == spec
    assert MLFFSpec.model_validate(spec.model_dump(mode="json")) == spec


def test_local_artifact_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        LocalArtifactRef.from_path(tmp_path / "missing.model")


def test_small_value_objects_forbid_removed_metadata(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.write_bytes(b"x")
    artifact = LocalArtifactRef.from_path(model)
    with pytest.raises(ValidationError):
        MLFFImplementation(
            name="package",
            version="1",
            role="calculator",
        )
    with pytest.raises(ValidationError):
        PretrainedMLFFSpec(
            name="model",
            version="1",
            artifacts={"model": artifact},
            loader="named",
        )


@pytest.mark.parametrize(
    "unsafe",
    (
        "",
        ".",
        "../escape",
        "/absolute",
        "C:/absolute",
        "a\\b",
        "a//b",
        "a/./b",
    ),
)
def test_submit_relative_path_rejects_unsafe_values(unsafe: str) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_submit_relative_path(unsafe)


def test_spec_builder_factory_raises_value_error_for_unknown_family() -> None:
    with pytest.raises(ValueError, match="Unsupported MLFF type"):
        mlff_spec_builder_factory("unknown_family")


def test_spec_builder_deep_copies_caller_parameter_mappings(
    tmp_path: Path,
) -> None:
    model = tmp_path / "mace.model"
    model.write_bytes(b"mace")
    training = {"custom": {"nested": [1]}}
    testing = {"default_dtype": "float32"}
    builder = MACESpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=model.parent,
        model_filename=model.name,
        training_parameters=training,
        testing_parameters=testing,
    )
    training["custom"]["nested"].append(999)
    testing["default_dtype"] = "float64"
    spec = builder.build()
    assert spec.training_parameters is not None
    assert spec.training_parameters["custom"]["nested"] == [1]
    assert spec.testing_parameters == {"default_dtype": "float32"}


def test_spec_builder_rejects_device_in_testing_parameters(
    mlff_spec_factory,
) -> None:
    with pytest.raises(ValueError, match="device"):
        mlff_spec_factory("mace", testing_parameters={"device": "cpu"})


@pytest.mark.parametrize(
    "key",
    (
        "device",
        "train_data_path",
        "valid_data_path",
        "load_model_path",
        "save_path",
        "save_checkpoint",
    ),
)
def test_mattersim_spec_builder_rejects_reserved_training_keys(
    key: str,
    mlff_spec_factory,
) -> None:
    with pytest.raises(ValueError, match="TEMPER-managed"):
        mlff_spec_factory("mattersim", training_parameters={key: "override"})


@pytest.mark.parametrize(
    "parameters",
    (
        {"eval_interval": True},
        {"ema": 0},
        {"swa": 0},
        {"save_all_checkpoints": 1},
    ),
)
def test_mace_spec_builder_rejects_bool_int_mismatches(
    parameters: dict,
    mlff_spec_factory,
) -> None:
    with pytest.raises(ValueError):
        mlff_spec_factory("mace", training_parameters=parameters)


@pytest.mark.parametrize(
    "parameters",
    (
        {"early_stop": 0.0},
        {"early_stop": False},
        {"start_stage2": None},
    ),
)
def test_nep89_spec_builder_rejects_invalid_early_stop_and_none_ints(
    parameters: dict,
    mlff_spec_factory,
) -> None:
    with pytest.raises(ValueError):
        mlff_spec_factory("nep89", training_parameters=parameters)


def test_deepmd_spec_builder_isolates_defaults_and_validates_model_and_sections(
    mlff_spec_factory,
) -> None:
    assert (
        DPA4CSpecBuilder.training_defaults["loss"]
        is not DPA4SpecBuilder.training_defaults["loss"]
    )
    with pytest.raises(ValueError, match="model.type"):
        mlff_spec_factory(
            "dpa4",
            training_parameters={
                "model": {"type": "standard", "type_map": ["H"]}
            },
        )
    with pytest.raises(ValueError, match="model.type"):
        mlff_spec_factory(
            "dpa4c",
            training_parameters={"model": {"type": "dpa4", "type_map": ["H"]}},
        )
    for section in ("loss", "learning_rate", "training_data"):
        with pytest.raises(ValueError, match=section):
            mlff_spec_factory("dpa4", training_parameters={section: "invalid"})
