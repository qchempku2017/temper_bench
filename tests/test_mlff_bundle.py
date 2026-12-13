"""Tests for atomic MLFF bundle construction and fixed folder writing."""

from __future__ import annotations

from collections.abc import Callable
import inspect
import json
import shutil
from pathlib import Path

from temper.mlff.pipeline.runner import make_evaluation_manifests

import pytest
from ase.io import write

from ruamel.yaml import YAML

from temper.mlff.spec_builders import DPA4SpecBuilder
from temper.schemas.mlff_train_bundle import MLFFTrainBundle
from temper.schemas.mlff_spec import MLFFSpec
from temper.schemas.train_unit import TrainingUnit
from temper.mlff.spec_builders import NEP89SpecBuilder
import temper.mlff.bundle_writers.base as writer_base
from temper.mlff.bundle_writers.base import MLFFBundleWriter
from temper.mlff.pipeline.training_adapters.nep89 import _nep_architecture
from temper.utils.file_paths import normalize_long_path

from conftest import make_frame, make_test_unit

FAMILIES = ("dpa4", "dpa4c", "mattersim", "mace", "sevennet", "nep89")
DEEPMD_TYPE_MAP = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni"
    " Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I"
    " Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir"
    " Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md"
    " No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
MODEL_FILES = {
    "dpa4": ("dpa4.pt",),
    "dpa4c": ("dpa4c.pt",),
    "mattersim": ("mattersim.pth",),
    "mace": ("mace.model",),
    "sevennet": ("sevennet.pth",),
    "nep89": ("nep89.txt",),
}
TRAINING_MARKERS = {
    "dpa4": "dp --pt train",
    "dpa4c": "dp --pt-expt train",
    "mattersim": "temper.mlff.pipeline.mattersim_final",
    "mace": "mace_run_train --config",
    "sevennet": "sevenn train",
    "nep89": "temper_bench run_pipeline bundle.json",
}


def test_bundle_schema_preserves_pair_and_adds_packaging_fields(
    finetune_training_unit,
    mlff_spec_factory,
) -> None:
    bundle = MLFFTrainBundle(
        training_unit=finetune_training_unit,
        mlff_spec=mlff_spec_factory("mace"),
    )
    assert set(type(bundle).model_fields) == {
        "training_unit",
        "mlff_spec",
        "mlff_train_bundle_id",
        "schema_version",
        "temper_version",
        "files",
    }
    assert bundle.unit_type == "finetune"
    assert (
        "file_mode"
        not in inspect.signature(bundle.write_submit_folder).parameters
    )
    assert not hasattr(bundle, "materialize_submit_folder")


def test_bundle_identity_and_monty_round_trip(
    tmp_path: Path,
    finetune_training_unit,
    mlff_spec_factory,
) -> None:
    spec = mlff_spec_factory("mace")
    first = MLFFTrainBundle(
        training_unit=finetune_training_unit,
        mlff_spec=spec,
    )
    repeated = MLFFTrainBundle(
        training_unit=finetune_training_unit.model_copy(),
        mlff_spec=spec.model_copy(),
    )
    assert first.mlff_train_bundle_id == repeated.mlff_train_bundle_id

    path = tmp_path / "bundle.json"
    first.to_json_file(path)
    assert MLFFTrainBundle.from_json_file(path) == first
    assert json.loads(path.read_text(encoding="utf-8")) == first.to_dict()


def test_finetune_requires_training_parameters(
    finetune_training_unit,
    mlff_spec_factory,
) -> None:
    with pytest.raises(ValueError, match="non-None"):
        MLFFTrainBundle(
            training_unit=finetune_training_unit,
            mlff_spec=mlff_spec_factory("mace", with_training=False),
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_zeroshot_writes_fixed_copied_inputs(
    family: str,
    tmp_path: Path,
    zeroshot_training_unit: TrainingUnit,
    mlff_spec_factory: Callable[..., MLFFSpec],
) -> None:
    """Write portable test-only inputs and derive pending test manifests.

    Parameters
    ----------
    family : str
        Backend family whose portable layout is checked.
    tmp_path : Path
        Destination for the copied bundle inputs.
    zeroshot_training_unit : TrainingUnit
        Test-only dataset descriptions.
    mlff_spec_factory : Callable
        Creates model specifications without importing backend packages.
    """
    bundle = MLFFTrainBundle(
        training_unit=zeroshot_training_unit,
        mlff_spec=mlff_spec_factory(family, with_training=False),
    )
    target = tmp_path / f"zero-{family}"
    result = write_prepared(bundle.write_submit_folder(target)[0])
    assert result == normalize_long_path(target)
    assert (target / "run.sh").is_file()
    assert not (target / "testing_inputs/test_config.json").exists()
    assert (target / "bundle.json").is_file()
    assert not (target / "runtime").exists()
    assert not (target / "bundle_manifest.json").exists()
    assert not (target / "training_inputs" / "train.extxyz").exists()
    for filename in MODEL_FILES[family]:
        copied = target / "pretrained_models" / filename
        assert copied.is_file()
        assert not copied.is_symlink()

    packaged = MLFFTrainBundle.from_json_file(target / "bundle.json")
    tests = make_evaluation_manifests(packaged, bundle_root=target)
    assert packaged.mlff_train_bundle_id == bundle.mlff_train_bundle_id
    assert [entry.source_filename for entry in tests] == list(
        zeroshot_training_unit.test_sets
    )
    assert packaged.mlff_spec.testing_parameters == {}
    assert tests[0].requested_properties == (
        "energy",
        "forces",
        "stress",
    )
    assert all(test.status == "pending" for test in tests)
    assert "device" not in packaged.mlff_spec.testing_parameters
    assert "training" not in training_script(target).lower()
    if family == "nep89":
        assert {item.name for item in packaged.mlff_spec.implementations
                if item.kind == "python_distribution"} == {
            "calorine"
        }


@pytest.mark.parametrize("family", FAMILIES)
def test_finetune_writes_native_training_and_automatic_stress(
    family: str,
    tmp_path: Path,
    finetune_training_unit,
    mlff_spec_factory,
) -> None:
    bundle = MLFFTrainBundle(
        training_unit=finetune_training_unit,
        mlff_spec=mlff_spec_factory(family),
    )
    target = write_prepared(
        bundle.write_submit_folder(tmp_path / f"fine-{family}")[0]
    )
    run_script = training_script(target)
    assert TRAINING_MARKERS[family] in run_script
    assert (target / "training_inputs" / "train.extxyz").is_file()
    assert (target / "training_inputs" / "validation.extxyz").is_file()
    if family in {"mace", "mattersim", "sevennet", "nep89"}:
        packaged = MLFFTrainBundle.from_json_file(target / "bundle.json")
        assert Path(packaged.files.training_output_files["trained_model"]).name.startswith("finetuned_")
    if family == "nep89":
        assert {
            item.name for item in packaged.mlff_spec.implementations
            if item.kind == "python_distribution"
        } == {"torchnep", "calorine"}

    if family in {"dpa4", "dpa4c"}:
        config = json.loads(
            (target / "training_inputs" / "input.json").read_text()
        )
        assert config["loss"]["start_pref_v"] == 5.0
        assert config["model"] == bundle.mlff_spec.training_parameters["model"]
        assert config["optimizer"] == {
            "type": "HybridMuon",
            "weight_decay": 0.001,
        }
        assert "optimizer" not in config["training"]
        assert config["training"]["numb_epoch"] == (
            60 if family == "dpa4" else 100
        )
        assert "--use-pretrain-script" in run_script
        assert "--output training_outputs/train_adapted.json" in run_script
        assert config["training"]["save_ckpt"] == "training_outputs/model.ckpt"
    elif family == "mattersim":
        assert "--include_stresses" in run_script
        assert "--batch_size 1" in run_script
        assert "--epochs 200" in run_script
        assert "--early_stop_patience 201" in run_script
    elif family == "mace":
        config = YAML(typ="safe").load(
            (target / "training_inputs" / "mace.yaml").read_text()
        )
        assert config["stress_weight"] == 1.0
        assert config["max_num_epochs"] == 100
        assert config["patience"] == 101
    elif family == "sevennet":
        config = YAML(typ="safe").load(
            (target / "training_inputs" / "sevennet.yaml").read_text()
        )
        assert config["train"]["is_train_stress"] is True
        assert config["train"]["epoch"] == 100
        assert set(config["model"]) == {
            "train_shift_scale",
            "train_denominator",
        }
        assert not (target / "runtime").exists()
        assert "temper.mlff.pipeline.data_preparation" not in run_script
        assert (
            "sevenn train training_outputs/sevennet_resolved.yaml"
            in run_script
        )
    else:
        config = (target / "training_inputs" / "nep.in").read_text()
        assert "type 2 H He" in config
        assert "zbl 2" in config
        assert "l_max 4 2 1" in config
        assert "epoch 100" in config
        assert "early_stop 0" in config
        assert "lambda_v 0.01" in config
        assert not (target / "training_inputs/run.sh").exists()


def test_new_training_parameters_reuse_the_same_split(
    tmp_path: Path,
    finetune_training_unit: TrainingUnit,
    mlff_spec_factory: Callable[..., MLFFSpec],
) -> None:
    """Change one MACE setting without changing the first run or split.

    Parameters
    ----------
    tmp_path : Path
        Destination of the first run.
    finetune_training_unit : TrainingUnit
        Original split with verified files.
    mlff_spec_factory : Callable[..., MLFFSpec]
        Builds a MACE specification with dummy weights.
    """
    old = MLFFTrainBundle(
        training_unit=finetune_training_unit, mlff_spec=mlff_spec_factory("mace"),
    )
    folder, packaged = old.write_submit_folder(tmp_path / "first")
    before = (folder / "bundle.json").read_bytes()
    spec = packaged.mlff_spec
    assert spec.training_parameters is not None
    new_spec = spec.model_copy(update={
        "training_parameters": {**spec.training_parameters, "batch_size": 8}
    })
    new = MLFFTrainBundle(training_unit=packaged.training_unit, mlff_spec=new_spec)
    assert new.training_unit == packaged.training_unit
    assert new.files is None
    assert new.mlff_train_bundle_id != packaged.mlff_train_bundle_id
    assert spec.training_parameters["batch_size"] == 4
    assert (folder / "bundle.json").read_bytes() == before


def test_nep_requires_validation_before_packaging(
    finetune_training_unit: TrainingUnit,
    mlff_spec_factory: Callable[..., MLFFSpec],
) -> None:
    """Catch a split without validation before submitting NEP-89.

    Parameters
    ----------
    finetune_training_unit : TrainingUnit
        Source of the training and test files.
    mlff_spec_factory : Callable[..., MLFFSpec]
        Creates fine-tuning specifications for both families.
    """
    fields = finetune_training_unit.model_dump(
        exclude={"training_unit_id", "dataset_sha256", "dataset_stress"}
    )
    unit = TrainingUnit(**(fields | {"val_set": None, "val_n_atoms": 0, "val_n_frames": 0}))
    with pytest.raises(ValueError, match="write_validation"):
        MLFFTrainBundle(training_unit=unit, mlff_spec=mlff_spec_factory("nep89"))
    MLFFTrainBundle(training_unit=unit, mlff_spec=mlff_spec_factory("mace"))


def test_no_stress_is_omitted_from_training_and_each_test(
    tmp_path: Path,
    mlff_dataset_root: Path,
    mlff_spec_factory: Callable[..., MLFFSpec],
) -> None:
    """Omit stress predictions and training losses when labels lack stress.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for packaging the calculation.
    mlff_dataset_root : Path
        Demo files used to create the training unit.
    mlff_spec_factory : Callable[..., MLFFSpec]
        Builder using a local example model.
    """
    domain = mlff_dataset_root / "demo_domain"
    for filename in (
        "train.extxyz",
        "validation.extxyz",
        "test_own.extxyz",
        "test_cross.extxyz",
    ):
        frame = make_frame("H2", -1.0, filename, stress=False)
        frame.set_cell([10, 10, 10])
        frame.set_pbc(True)
        write(domain / filename, frame, format="extxyz")

    target = write_prepared(
        MLFFTrainBundle(
            training_unit=make_test_unit(mlff_dataset_root, finetune=True),
            mlff_spec=mlff_spec_factory("mace"),
        ).write_submit_folder(tmp_path / "no-stress")[0]
    )
    training = YAML(typ="safe").load(
        (target / "training_inputs" / "mace.yaml").read_text()
    )
    packaged = MLFFTrainBundle.from_json_file(target / "bundle.json")
    testing = make_evaluation_manifests(packaged, bundle_root=target)
    assert training["stress_weight"] == 0.0
    assert all(
        dataset.requested_properties == ("energy", "forces")
        for dataset in testing
    )


def test_deepmd_embeds_matching_json_and_full_element_type_map(
    tmp_path: Path,
    mlff_dataset_root: Path,
) -> None:
    """Preserve the full element order in the copied DeepMD configuration.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for packaging the calculation.
    mlff_dataset_root : Path
        Demo files used to create the training unit.
    """
    model = tmp_path / "dpa4.pt"
    model.write_bytes(b"checkpoint")
    model.with_suffix(".json").write_text(
        json.dumps(
            {
                "model": {"type": "dpa4", "type_map": DEEPMD_TYPE_MAP},
            }
        )
    )
    domain = mlff_dataset_root / "demo_domain"
    write(
        domain / "validation.extxyz",
        make_frame("He", -1.0, "validation"),
        format="extxyz",
    )
    spec = DPA4SpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=model.parent,
        model_filename=model.name,
        training_parameters={"numb_epoch": 7},
    ).build()

    target = write_prepared(
        MLFFTrainBundle(
            training_unit=make_test_unit(mlff_dataset_root, finetune=True),
            mlff_spec=spec,
        ).write_submit_folder(tmp_path / "deepmd-template")[0]
    )
    config = json.loads(
        (target / "training_inputs" / "input.json").read_text()
    )
    run_script = training_script(target)

    assert config["model"] == {"type": "dpa4", "type_map": DEEPMD_TYPE_MAP}
    assert set(spec.pretrained_model.artifacts) == {"model"}
    assert list((target / "pretrained_models").iterdir()) == [
        target / "pretrained_models/dpa4.pt"
    ]
    assert config["training"]["numb_epoch"] == 7
    assert config["training"]["disp_freq"] == 100
    assert (
        not {
            "numb_steps",
            "stop_batch",
            "num_step",
            "num_steps",
            "numb_step",
            "num_epochs",
            "num_epoch",
            "numb_epochs",
        }
        & config["training"].keys()
    )
    assert config["learning_rate"]["start_lr"] == 1e-4
    assert (
        "--finetune pretrained_models/dpa4.pt --use-pretrain-script"
        in run_script
    )
    assert "--output training_outputs/train_adapted.json" in run_script
    assert "cp " not in run_script
    assert "freeze" not in run_script


def test_nep_without_stress_disables_virial_losses(
    tmp_path: Path,
    mlff_dataset_root: Path,
    mlff_spec_factory: Callable[..., MLFFSpec],
) -> None:
    """Disable NEP virial losses for training files without stress.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for packaging the calculation.
    mlff_dataset_root : Path
        Demo files used to create the training unit.
    mlff_spec_factory : Callable[..., MLFFSpec]
        Builder using a local example model.
    """
    domain = mlff_dataset_root / "demo_domain"
    for filename in ("train.extxyz", "validation.extxyz"):
        frame = make_frame("H", -1.0, filename, stress=False)
        frame.set_cell([10, 10, 10])
        frame.set_pbc(True)
        write(domain / filename, frame, format="extxyz")

    target = write_prepared(
        MLFFTrainBundle(
            training_unit=make_test_unit(mlff_dataset_root, finetune=True),
            mlff_spec=mlff_spec_factory("nep89"),
        ).write_submit_folder(tmp_path / "nep-no-stress")[0]
    )
    config = (target / "training_inputs" / "nep.in").read_text()
    assert "lambda_v 0.0" in config
    assert "stage2_lambda_v 0.0" in config


def test_nep_rejects_unsupported_checkpoint_headers(
    tmp_path: Path,
    finetune_training_unit,
) -> None:
    model = tmp_path / "nep.txt"
    model.write_text("nep3 1 H\n", encoding="utf-8")
    spec = NEP89SpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=model.parent,
        model_filename=model.name,
        training_parameters={},
    ).build()

    with pytest.raises(ValueError, match="nep4"):
        write_prepared(
            MLFFTrainBundle(
                training_unit=finetune_training_unit,
                mlff_spec=spec,
            ).write_submit_folder(tmp_path / "bad-nep")[0]
        )


@pytest.mark.parametrize(
    ("header", "message"),
    (
        (
            (
                "nep4 2 H\ncutoff 6 5\nn_max 4 4\nbasis_size 8 8\n"
                "l_max 4 2 1\nANN 80 0\n"
            ),
            "element count",
        ),
        (
            (
                "nep4_zbl 1 H\nzbl 1 3\ncutoff 6 5\nn_max 4 4\n"
                "basis_size 8 8\nl_max 4 2 1\nANN 80 0\n"
            ),
            "half the outer cutoff",
        ),
    ),
)
def test_nep_header_validation(
    tmp_path: Path,
    header: str,
    message: str,
) -> None:
    model = tmp_path / "invalid-nep.txt"
    model.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _nep_architecture(model)


def test_nep_header_derives_typewise_zbl_and_full_type_order(
    tmp_path: Path,
) -> None:
    model = tmp_path / "nep.txt"
    model.write_text(
        "nep4_zbl 3 Cr Co Ni\n"
        "zbl 1.25 2.5 0.7\n"
        "cutoff 6 4 134 42\n"
        "n_max 8 8\n"
        "basis_size 12 12\n"
        "l_max 4 2 1\n"
        "ANN 80 0\n",
        encoding="utf-8",
    )

    lines, symbols = _nep_architecture(model)

    assert lines == [
        "version 4",
        "type 3 Cr Co Ni",
        "zbl 2.5",
        "use_typewise_cutoff_zbl 0.7",
        "cutoff 6 4",
        "n_max 8 8",
        "basis_size 12 12",
        "l_max 4 2 1",
        "neuron 80",
    ]
    assert symbols == {"Cr", "Co", "Ni"}


def test_nep_rejects_training_elements_absent_from_checkpoint(
    tmp_path: Path,
    finetune_training_unit,
) -> None:
    model = tmp_path / "nep.txt"
    model.write_text(
        "nep4 1 He\n"
        "cutoff 6 5\n"
        "n_max 4 4\n"
        "basis_size 8 8\n"
        "l_max 4 2 1\n"
        "ANN 80 0\n",
        encoding="utf-8",
    )
    spec = NEP89SpecBuilder(
        model_name="test-model",
        model_version="test-release",
        pretrained_model_dir=model.parent,
        model_filename=model.name,
        training_parameters={},
    ).build()

    with pytest.raises(ValueError, match="absent.*'H'"):
        write_prepared(
            MLFFTrainBundle(
                training_unit=finetune_training_unit,
                mlff_spec=spec,
            ).write_submit_folder(tmp_path / "missing-nep-element")[0]
        )


def test_mixed_stress_within_dataset_is_rejected(
    mlff_dataset_root: Path,
) -> None:
    """Reject mixed stress availability at the first construction.

    Parameters
    ----------
    mlff_dataset_root : Path
        Root containing the test file to populate with mixed labels.
    """
    source = mlff_dataset_root / "demo_domain" / "test_own.extxyz"
    write(
        source,
        [
            make_frame("H", -1, "with", stress=True),
            make_frame("H", -1, "without", stress=False),
        ],
        format="extxyz",
    )
    with pytest.raises(ValueError, match="mixes frames"):
        make_test_unit(mlff_dataset_root, finetune=False)


def test_train_validation_stress_disagreement_is_rejected(
    mlff_dataset_root: Path,
) -> None:
    """Require compatible labels before constructing a training bundle.

    Parameters
    ----------
    mlff_dataset_root : Path
        Temporary split containing a training file with stress labels.
    """
    validation = mlff_dataset_root / "demo_domain" / "validation.extxyz"
    frame = make_frame("H", -1, "validation", stress=False)
    frame.set_cell([10, 10, 10])
    frame.set_pbc(True)
    write(validation, frame, format="extxyz")
    with pytest.raises(ValueError, match="disagree"):
        make_test_unit(mlff_dataset_root, finetune=True)


def test_artifact_hash_is_checked_again_before_copy(
    tmp_path: Path,
    zeroshot_training_unit,
    mlff_spec_factory,
) -> None:
    spec = mlff_spec_factory("mace", with_training=False)
    spec.pretrained_model.artifacts["model"].path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after"):
        write_prepared(
            MLFFTrainBundle(
                training_unit=zeroshot_training_unit,
                mlff_spec=spec,
            ).write_submit_folder(tmp_path / "changed")[0]
        )


def test_writer_uses_configured_submit_directories(
    monkeypatch,
    tmp_path: Path,
    zeroshot_training_unit,
    mlff_spec_factory,
) -> None:
    monkeypatch.setattr(
        writer_base, "DEFAULT_MLFF_TESTING_INPUTS_DIR", "inputs/datasets"
    )
    monkeypatch.setattr(
        writer_base, "DEFAULT_MLFF_MODELS_DIR", "inputs/models"
    )
    target = write_prepared(
        MLFFTrainBundle(
            training_unit=zeroshot_training_unit,
            mlff_spec=mlff_spec_factory("mace", with_training=False),
        ).write_submit_folder(tmp_path / "custom-layout")[0]
    )

    assert (target / "inputs" / "datasets" / "test_own.extxyz").is_file()
    assert (target / "inputs" / "models" / "mace.model").is_file()
    assert not (target / "runtime").exists()
    packaged = MLFFTrainBundle.from_json_file(target / "bundle.json")
    assert packaged.files.result_manifest == "results.json"
    tests = make_evaluation_manifests(packaged, bundle_root=target)
    assert tests[0].execution_input_path == "inputs/datasets/test_own.extxyz"
    assert "config" not in packaged.files.test_input_files


def test_temporary_submit_folder_is_caller_owned(
    zeroshot_training_unit: TrainingUnit,
    mlff_spec_factory: Callable[..., MLFFSpec],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep automatically allocated attempt folders until the caller removes them.

    Parameters
    ----------
    zeroshot_training_unit : TrainingUnit
        Test-only dataset references for the bundle.
    mlff_spec_factory : Callable[..., MLFFSpec]
        Factory for a valid model specification with local weights.
    tmp_path : Path
        Isolated working directory for the default bundle root.
    monkeypatch : pytest.MonkeyPatch
        Fixture restoring the working directory after the test.
    """
    monkeypatch.chdir(tmp_path)
    target = write_prepared(
        MLFFTrainBundle(
            training_unit=zeroshot_training_unit,
            mlff_spec=mlff_spec_factory("mace", with_training=False),
        ).write_submit_folder()[0]
    )
    try:
        assert target.is_dir()
    finally:
        shutil.rmtree(target)


def test_base_writer_has_no_copy_strategy_surface() -> None:
    assert (
        "file_mode"
        not in inspect.signature(
            MLFFBundleWriter.write_submit_folder
        ).parameters
    )


def write_prepared(target):
    """Exercise backend generation on the runtime side of the bundle
    boundary."""
    from temper.mlff.pipeline.runner import prepare_bundle

    prepare_bundle(target / "bundle.json")
    return target


def test_writer_uses_spec_filenames_without_rendering(
    tmp_path: Path,
    finetune_training_unit: TrainingUnit,
    mlff_spec_factory: Callable[..., MLFFSpec],
) -> None:
    """Copy the checkpoint to the name recorded in the specification.

    Parameters
    ----------
    tmp_path : Path
        Temporary destination for the packaged bundle.
    finetune_training_unit : TrainingUnit
        Training unit with readable source datasets.
    mlff_spec_factory : Callable[..., MLFFSpec]
        Fixture creating a specification and its checkpoint.
    """

    bundle = MLFFTrainBundle(
        training_unit=finetune_training_unit,
        mlff_spec=mlff_spec_factory("mace"),
    )
    bundle.mlff_spec.file_layout.pretrained_model_filename = "custom.model"
    before = bundle.model_dump()

    target, packaged = MLFFBundleWriter(bundle).write_submit_folder(
        tmp_path / "job"
    )
    assert (target / "pretrained_models/custom.model").is_file()
    assert packaged.files.pretrained_model == "pretrained_models/custom.model"
    assert "config" not in packaged.files.test_input_files
    assert not (
        target / packaged.files.training_input_files["config"]
    ).exists()
    assert not (
        target / packaged.files.training_input_files["script"]
    ).exists()
    assert bundle.model_dump() == before

    sentinel = target / "keep.txt"
    sentinel.write_text("existing")
    with pytest.raises(FileExistsError):
        MLFFBundleWriter(bundle).write_submit_folder(target)
    assert sentinel.read_text() == "existing"


def training_script(target):
    path = target / "training_inputs/run.sh"
    return (path if path.exists() else target / "run.sh").read_text()
