"""Submit or inspect a tiny JobManager round trip from the local
host.

Usage: python validate_roundtrip.py submit|check WORKSPACE MODEL
RESOURCE_FILE. Inputs and downloaded outputs are owned by WORKSPACE. The
optional --family selects mace (default), dpa4, or dpa4c. DeepMD requires
the matching explicit JSON beside MODEL. Each submission uses one GPU.
The check command writes concise evidence after successful hash
verification and remote cleanup; callers can then remove WORKSPACE after
copying roundtrip-result.json elsewhere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from uuid import UUID

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from temper.job_management.manager import JobManager
from temper.job_management.schemas.resources import RemoteResource
from temper.mlff.spec_builders import mlff_spec_builder_factory
from temper.schemas.mlff_train_bundle import MLFFTrainBundle
from temper.schemas.train_unit import TrainingUnit
from temper.utils.defaults import DEFAULT_METRIC_NAMES


def main() -> None:
    """Execute the submit or check round-trip command.

    Submits a tiny single-GPU training/evaluation bundle through
    ``JobManager`` when invoked with ``submit``, or synchronizes and
    verifies downloaded predictions and cleanup status when invoked with
    ``check``. Exits with status code ``1`` if the synchronized attempt
    failed or recorded an error.

    Raises
    ------
    ValueError
        If an unsupported action is requested or bundle inputs are
        invalid.
    RuntimeError
        If ``check`` does not find exactly one attempt, if cleanup
        completed without successful computation, or if downloaded
        predictions have invalid shapes or non-finite values.
    OSError
        If workspace files, resource configuration, or downloaded
        outputs cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("submit", "check"),
        help="Whether to submit a new round-trip job or synchronize and verify it.",
    )
    parser.add_argument(
        "workspace",
        help="Local directory owning toy inputs, JobManager state, and evidence JSON.",
    )
    parser.add_argument(
        "model",
        help="Path to the local pretrained checkpoint file.",
    )
    parser.add_argument(
        "resource_file",
        help="Path to the RemoteResource YAML or JSON configuration file.",
    )
    parser.add_argument(
        "--family",
        choices=("mace", "dpa4", "dpa4c"),
        default="mace",
        help="MLFF family to test in the round trip (default: mace).",
    )
    args = parser.parse_args()
    action, workspace, model, resource_file = (
        args.action,
        args.workspace,
        args.model,
        args.resource_file,
    )
    root = Path(workspace).resolve()
    manager = JobManager(root / "jobs")
    if action == "submit":
        data = root / "data" / "toy"
        data.mkdir(parents=True)
        frames = []
        for index in range(6):
            atoms = bulk("Cu", "fcc", a=3.60 + index * 0.015, cubic=True)
            atoms.positions[0, 0] += 0.01 * (index + 1)
            atoms.calc = EMT()
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=atoms.get_potential_energy(),
                forces=atoms.get_forces(),
                stress=atoms.get_stress(),
            )
            frames.append(atoms)
        for name, selected in (
            ("train", frames[:4]),
            ("val", frames[4:5]),
            ("test", frames[5:]),
        ):
            write(data / (name + ".extxyz"), selected)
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
            split_id=UUID("0c112fa7-ec27-5ee2-829d-ef1cb92e8238"),
            train_set="train.extxyz",
            val_set="val.extxyz",
            test_sets=("test.extxyz",),
            test_set_group_names={"test.extxyz": "copper"},
            required_metric_names=DEFAULT_METRIC_NAMES,
            root_path=root / "data",
        )
        checkpoint = Path(model).resolve()
        training = (
            {"max_num_epochs": 1, "batch_size": 1}
            if args.family == "mace"
            else {
                "numb_epoch": 1,
                "save_freq": 1,
                "disp_freq": 1,
                "training_data": {"batch_size": 1},
                "validation_data": {"batch_size": 1},
            }
        )
        spec = mlff_spec_builder_factory(args.family)(
            model_name="compatibility-smoke",
            model_version="20261027",
            pretrained_model_dir=checkpoint.parent,
            model_filename=checkpoint.name,
            training_parameters=training,
        ).build()
        record = manager.submit(
            MLFFTrainBundle(training_unit=unit, mlff_spec=spec),
            RemoteResource.from_file(resource_file),
        )
    elif action == "check":
        records = manager.synchronize()
        if len(records) != 1:
            raise RuntimeError("Expected exactly one round-trip attempt.")
        record = records[0]
        if record.cleanup_status == "completed":
            if record.computation_status != "completed":
                raise RuntimeError(
                    "Round-trip attempt did not complete computation:"
                    f" {record.model_dump_json()}"
                )
            folder = manager.store.path(record)
            packaged = MLFFTrainBundle.from_json_file(
                folder / "bundle.json", context={"verify_files": False}
            )
            if packaged.files is None:
                raise RuntimeError(
                    "Downloaded bundle.json is missing packaged files metadata."
                )
            prediction_path = (
                folder / packaged.files.test_output_files["test.extxyz"]
            )
            with np.load(prediction_path) as predictions:
                for key, shape in {
                    "energies": (1,),
                    "forces": (4, 3),
                    "stresses": (1, 3, 3),
                }.items():
                    if predictions[key].shape != shape:
                        raise RuntimeError(
                            f"Unexpected shape for {key}:"
                            f" {predictions[key].shape} != {shape}."
                        )
                    if not np.isfinite(predictions[key]).all():
                        raise RuntimeError(
                            f"Non-finite prediction values in {key}."
                        )
            (root / "roundtrip-result.json").write_text(
                record.model_dump_json(indent=2), encoding="utf-8"
            )
    else:
        raise ValueError("Action must be submit or check.")
    print(
        json.dumps(
            {
                "submission": record.submission_status,
                "computation": record.computation_status,
                "cleanup": record.cleanup_status,
                "error": record.error,
                "attempt": record.attempt_folder_name,
                "dispatcher": record.dispatcher,
            },
            indent=2,
        )
    )
    if (
        record.error is not None
        or record.submission_status == "failed"
        or record.computation_status in {"failed", "cancelled"}
        or record.cleanup_status == "failed"
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
