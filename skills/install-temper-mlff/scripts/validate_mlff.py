"""Validate one MLFF family inside a scheduler-provided single-GPU
allocation."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import distribution, distributions, version
import json
import os
from pathlib import Path
import platform
import re
import sys
import uuid


def _normalize_name(name: str) -> str:
    """Normalize a Python distribution name according to PEP 503.

    Parameters
    ----------
    name : str
        Raw distribution name from installed package metadata.

    Returns
    -------
    str
        Lowercase distribution name with runs of ``-``, ``_``, and ``.``
        collapsed to a single ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> None:
    """Run a single-GPU training and evaluation smoke test for one MLFF family.

    Builds a tiny periodic Cu dataset, packages an ``MLFFTrainBundle``,
    executes ``run_pipeline`` on the single allocated CUDA GPU, verifies
    prediction finiteness/shapes and exported artifacts, and writes
    provenance to ``smoke-<family>/result.json``.

    Raises
    ------
    ValueError
        If invoked outside a Slurm/PBS allocation without ``--local-wsl``
        on a WSL2 kernel.
    RuntimeError
        If CUDA is unavailable, more than one GPU is visible, prediction
        arrays are non-finite or have unexpected shapes, or expected
        trained/temporary model artifacts do not match policy.
    OSError
        If the smoke workspace, model file, or output JSON cannot be
        accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "family",
        choices=("mace", "mattersim", "nep89", "sevennet", "dpa4", "dpa4c"),
        help="MLFF family to validate.",
    )
    parser.add_argument(
        "model",
        help="Path to the pretrained checkpoint file for the selected family.",
    )
    parser.add_argument(
        "--local-wsl",
        action="store_true",
        help="Permit running outside Slurm/PBS on a local WSL2 host.",
    )
    arguments = parser.parse_args()

    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID")
    local_wsl = (
        arguments.local_wsl and "microsoft" in platform.release().lower()
    )
    if not (job_id or local_wsl):
        raise ValueError(
            "Use a scheduler allocation or explicit --local-wsl."
        )

    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA must be available for GPU smoke validation.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expose only the single GPU allocated by the scheduler."
        )
    print(
        "GPU",
        torch.cuda.get_device_name(),
        "TORCH",
        torch.__version__,
        flush=True,
    )
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    import temper
    from temper.mlff.pipeline.runner import prepare_bundle, run_pipeline
    from temper.mlff.spec_builders import mlff_spec_builder_factory
    from temper.schemas.mlff_train_bundle import MLFFTrainBundle
    from temper.schemas.train_unit import TrainingUnit
    from temper.utils.defaults import DEFAULT_METRIC_NAMES

    family, model_arg = arguments.family, arguments.model
    root = Path.cwd() / ("smoke-" + family)
    root.mkdir()
    data = root / "data" / "toy"
    data.mkdir(parents=True)
    frames = []
    for index in range(6):
        atoms = bulk("Cu", "fcc", a=3.60 + index * 0.015, cubic=True)
        atoms.positions[0, 0] += 0.01 * (index + 1)
        atoms.calc = EMT()
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        stress = atoms.get_stress()
        atoms.calc = SinglePointCalculator(
            atoms, energy=energy, forces=forces, stress=stress
        )
        frames.append(atoms)
    write(data / "train.extxyz", frames[:4])
    write(data / "val.extxyz", frames[4:5])
    write(data / "test.extxyz", frames[5:])
    unit = TrainingUnit(
        domain="toy",
        grouping_strategy="as_specified",
        group_name="copper",
        method="random",
        repeat_id=0,
        train_n_frames=4,
        val_n_frames=1,
        test_n_frames=1,
        train_n_atoms=16,
        val_n_atoms=4,
        test_n_atoms=4,
        split_id=uuid.UUID("0c112fa7-ec27-5ee2-829d-ef1cb92e8238"),
        train_set="train.extxyz",
        val_set="val.extxyz",
        test_sets=("test.extxyz",),
        test_set_group_names={"test.extxyz": "copper"},
        required_metric_names=DEFAULT_METRIC_NAMES,
        root_path=root / "data",
    )
    overrides = {
        "mace": {"max_num_epochs": 1, "batch_size": 1},
        "mattersim": {"epochs": 1, "batch_size": 2},
        "sevennet": {"epoch": 1, "batch_size": 1, "per_epoch": 1},
        "nep89": {"epoch": 1, "batch": 1},
        "dpa4": {"numb_epoch": 1, "save_freq": 1, "disp_freq": 1},
        "dpa4c": {"numb_epoch": 1, "save_freq": 1, "disp_freq": 1},
    }
    model = Path(model_arg).resolve()
    spec = mlff_spec_builder_factory(family)(
        model_name="deployment-smoke",
        model_version="20261026",
        model_filename=model.name,
        pretrained_model_dir=model.parent,
        training_parameters=overrides[family],
    ).build()
    bundle = MLFFTrainBundle(training_unit=unit, mlff_spec=spec)
    folder, packaged = bundle.write_submit_folder(root / "bundle")
    if packaged.files is None:
        raise RuntimeError("Packaged bundle is missing files metadata.")
    if family in ("dpa4", "dpa4c"):
        adapter = prepare_bundle(folder / "bundle.json")
        config_path = folder / adapter.input_path("config")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["model"].pop("type")
        config["training"]["optimizer"] = config.pop("optimizer")
        config_path.write_text(json.dumps(config), encoding="utf-8")
    run_pipeline(folder / "bundle.json")
    expected_shapes = {
        "energies": (1,),
        "forces": (4, 3),
        "stresses": (1, 3, 3),
    }
    test_prediction_path = (
        folder / packaged.files.test_output_files["test.extxyz"]
    )
    with np.load(test_prediction_path) as pred:
        for key, expected_shape in expected_shapes.items():
            if not np.isfinite(pred[key]).all():
                raise RuntimeError(f"Non-finite prediction values in {key}.")
            if pred[key].shape != expected_shape:
                raise RuntimeError(
                    f"Unexpected shape for {key}: {pred[key].shape} != {expected_shape}."
                )
        prediction_shapes = {
            key: list(pred[key].shape) for key in expected_shapes
        }
    trained = folder / packaged.files.training_output_files["trained_model"]
    if not trained.is_file() or trained.stat().st_size <= 0:
        raise RuntimeError(
            f"Expected non-empty trained model artifact at {trained}."
        )
    with model.open("rb") as model_stream:
        pretrained_sha256 = hashlib.file_digest(
            model_stream, "sha256"
        ).hexdigest()
    result: dict[str, object] = {
        "family": family,
        "job_id": job_id,
        "local_wsl": local_wsl,
        "gpu": torch.cuda.get_device_name(),
        "visible_gpu_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "training": "passed",
        "ASE_energy_forces_stress": "passed",
        "model_bytes": trained.stat().st_size,
        "environment_prefix": sys.prefix,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "temper": version("temper-bench"),
        "training_parameters": overrides[family],
        "pretrained_sha256": pretrained_sha256,
        "prediction_shapes": prediction_shapes,
    }
    if family in ("dpa4", "dpa4c"):
        if packaged.files.evaluation_model is None:
            raise RuntimeError(
                "DeepMD bundle is missing evaluation_model path."
            )
        if (folder / packaged.files.evaluation_model).exists():
            raise RuntimeError(
                "Temporary DeepMD evaluation model was not cleaned up."
            )
        result["freeze_and_cleanup"] = "passed"
        result["legacy_configuration_normalized"] = True
    packages: dict[str, str] = {}
    normalized_packages: dict[str, str] = {}
    for item in distributions():
        dist_name = item.metadata["Name"]
        normalized = _normalize_name(dist_name)
        if normalized in normalized_packages:
            continue
        packages[dist_name] = item.version
        normalized_packages[normalized] = dist_name
    result["packages"] = packages
    source_root = Path(temper.__file__).parent
    result["temper_source_files"] = {
        str(path.relative_to(source_root)): (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )
        for path in sorted(source_root.rglob("*.py"))
    }
    result["temper_base_revision"] = os.environ.get("TEMPER_BASE_REVISION")
    source_archive = Path(
        os.environ.get(
            "TEMPER_SOURCE_ARCHIVE",
            source_root.parent.parent / "source.tar.gz",
        )
    )
    if source_archive.is_file():
        with source_archive.open("rb") as archive_stream:
            archive_sha256: str | None = hashlib.file_digest(
                archive_stream, "sha256"
            ).hexdigest()
    else:
        archive_sha256 = None
    result["temper_source_archive_sha256"] = archive_sha256
    dependency_files: dict[str, str] = {}
    for package, names in {
        "mace-torch": ["mace/cli/run_train.py"],
        "mattersim": [
            "mattersim/forcefield/potential.py",
            "mattersim/datasets/utils/converter.py",
        ],
    }.items():
        if package not in normalized_packages:
            continue
        installed = distribution(normalized_packages[package])
        for name in names:
            path = Path(installed.locate_file(name))
            dependency_files[name] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    result["dependency_source_files"] = dependency_files
    (root / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
