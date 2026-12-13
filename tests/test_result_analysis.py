"""Scientific reductions, independent plane detection and bundle-wide selection."""
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from ase import Atoms

from temper.entrypoints.main import main
from temper.job_management.schemas.records import JobRecord
from temper.result_analysis.compute import (
    compute_metrics,
    iter_bundle_metrics,
    make_metric,
)
from temper.result_analysis.errors import _statistics
from temper.result_analysis.io import read_metrics, write_metrics
from temper.result_analysis.regions import detect_planes
from temper.results_loading import load_latest_successful_result
from temper.schemas.group import GroupedDomain
from temper.schemas.info import load_info_entries_from_datadir
from temper.schemas.mlff_experiment_result import MLFFExperimentManifest
from temper.utils.file_hashing import file_sha256
from conftest import make_test_unit
from test_results_loading import saved_result


def test_metric_selection(extxyz_domain: Path, metadata_payload: dict) -> None:
    """Read overrides through the metadata filter and intersect all source files.

    Parameters
    ----------
    extxyz_domain : Path
        Temporary two-file domain.
    metadata_payload : dict
        Metadata for those source files.
    """
    path = extxyz_domain / "metadata.json"
    metadata_payload["info"][0]["system_type"] = ["Si SURFACE"]
    metadata_payload["info"][1]["required_metric_names"] = [
        "energy_errors",
        "surface_force_errors",
    ]
    path.write_text(json.dumps(metadata_payload))
    entries = load_info_entries_from_datadir(extxyz_domain)
    grouped = GroupedDomain(
        domain=extxyz_domain.name,
        info_entries=entries,
        grouping_strategy="all",
        groups={"all": [entry.filename for entry in entries]},
    )
    assert grouped.required_metric_names == (
        "energy_errors",
        "surface_force_errors",
    )
    entries[0].system_type = ["bulk"]
    assert grouped.required_metric_names == ("energy_errors",)
    entries[0].domain = "Si_Surface"
    assert grouped.required_metric_names == (
        "energy_errors",
        "surface_force_errors",
    )
    entries[1].required_metric_names = ()
    assert grouped.required_metric_names == ()


def test_variable_size_errors_and_timing(saved_result: Path) -> None:
    """Pool unequal frames and check independent stress components and training time.

    Parameters
    ----------
    saved_result : Path
        Completed experiment with known residuals and fitted/tested groups.
    """
    experiment = MLFFExperimentManifest.from_json_file(
        saved_result
    ).load_results(base_dir=saved_result.parent)
    own = experiment.evaluation_results[0]
    own.predictions["forces"][:] = own.references["forces"] + [
        [3, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    own.predictions["stresses"][:] = own.references["stresses"]
    own.predictions["stresses"][:, 0, 1] += 6
    own.predictions["stresses"][:, 1, 0] += 6
    metrics = compute_metrics(experiment)
    energy = metrics["energy_errors"][0].pooled
    assert energy.values == pytest.approx({"mae": 2.5, "rmse": np.sqrt(6.5)})
    force = metrics["force_errors"][0].pooled
    assert force.count == 3
    assert force.values["mae_x"] == 1
    assert force.values["rmse_x"] == pytest.approx(np.sqrt(3))
    assert force.values["mae"] == pytest.approx(1 / 3)
    assert force.values["rmse"] == 1
    assert metrics["stress_errors"][0].pooled.values == pytest.approx(
        {"mae": 1, "rmse": np.sqrt(6)}
    )
    training = metrics["training_time_per_atom"][0]
    assert (
        training.atom_presentations
        == 2
        * experiment.bundle.mlff_spec.training_parameters["max_num_epochs"]
    )
    assert training.seconds_per_atom == 12.5 / training.atom_presentations
    timing = metrics["evaluation_time_per_atom"]
    assert [
        (row.dataset_role, row.source_group_name) for row in timing
    ] == [
        ("test", "hydrogen"),
        ("test", "helium"),
        ("train", "hydrogen"),
    ]
    assert timing[0].seconds_per_atom == 1 / 3


@pytest.mark.parametrize("kind", ["surface", "interface"])
def test_frame_independent_planes(kind: str) -> None:
    """Preserve selections under rotation, translation, wrapping and reordering.

    Parameters
    ----------
    kind : str
        Slab or chemical bilayer detector under test.
    """
    points = [
        (x, y, z) for z in range(12) for x in (0, 1, 2) for y in (0, 1, 2)
    ]
    symbols = ["Li" if z < 6 or x == 0 else "Cl" for x, y, z in points]
    atoms = Atoms(
        symbols,
        positions=points,
        cell=[3, 3, 22 if kind == "surface" else 12],
        pbc=True,
    )
    _, original = detect_planes(atoms, kind, cutoff_angstrom=1.1)
    assert 0 < original.sum() < len(atoms)
    if kind == "surface":
        np.testing.assert_array_equal(
            original, np.isin(atoms.positions[:, 2], [0, 1, 10, 11])
        )
    else:
        np.testing.assert_array_equal(
            original, np.isin(atoms.positions[:, 2], [0, 5, 6, 11])
        )
    moved = atoms[::-1]
    moved.translate([1.3, 0.4, 7.8])
    moved.wrap()
    moved.rotate(37, "y", rotate_cell=True)
    _, classified = detect_planes(moved, kind, cutoff_angstrom=1.1)
    np.testing.assert_array_equal(classified, original[::-1])
    _, repeated = detect_planes(atoms, kind, cutoff_angstrom=1.1)
    np.testing.assert_array_equal(repeated, original)
    if kind == "interface":
        atoms.numbers[:] = 3
        with pytest.raises(ValueError, match="unambiguous"):
            detect_planes(atoms, kind, cutoff_angstrom=1.1)


def test_nonperiodic_slab_and_ternary_interface_planes() -> None:
    """Detect non-periodic slab terminations and ternary interfaces deterministically."""
    points = [
        (x, y, z) for z in range(6) for x in (0, 1, 2) for y in (0, 1, 2)
    ]
    slab = Atoms(
        "Si" * len(points),
        positions=points,
        cell=[3, 3, 16],
        pbc=[True, True, False],
    )
    planes, near_mask = detect_planes(slab, "surface", cutoff_angstrom=1.1)
    assert planes.offsets_angstrom == (5.0, 0.0)
    np.testing.assert_array_equal(
        near_mask, np.isin(slab.positions[:, 2], [0, 1, 4, 5])
    )

    ternary_points = [
        (x, y, z) for z in range(12) for x in (0, 1, 2) for y in (0, 1, 2)
    ]
    ternary_symbols = [
        ("Li" if (x + y) % 2 == 0 else "Na") if z < 6 else "Cl"
        for x, y, z in ternary_points
    ]
    ternary = Atoms(
        ternary_symbols,
        positions=ternary_points,
        cell=[3, 3, 12],
        pbc=True,
    )
    _, original_mask = detect_planes(ternary, "interface", cutoff_angstrom=1.1)
    shifted = ternary.copy()
    shifted.translate([0.7, 1.1, 4.3])
    shifted.wrap()
    _, shifted_mask = detect_planes(shifted, "interface", cutoff_angstrom=1.1)
    np.testing.assert_array_equal(shifted_mask, original_mask)


def test_region_reductions_and_empty_bulk(saved_result: Path) -> None:
    """Use different frame sizes and keep an empty bulk selection explicit.

    Parameters
    ----------
    saved_result : Path
        Completed experiment supplying dataset provenance and bundle settings.
    """
    experiment = MLFFExperimentManifest.from_json_file(
        saved_result
    ).load_results(base_dir=saved_result.parent)
    experiment.bundle.training_unit.required_metric_names = (
        "surface_force_errors",
    )
    # Planar layers separated from their periodic images by wide vacuum.
    frames = tuple(
        Atoms(
            "Si" * (9 * layers),
            cell=[3, 3, 24],
            pbc=True,
            positions=[
                (x, y, 2 * z)
                for z in range(layers)
                for x in range(3)
                for y in range(3)
            ],
        )
        for layers in (2, 5)
    )
    counts = [len(frame) for frame in frames]
    force = np.ones((sum(counts), 3))
    force[: counts[0]] *= 3
    data = replace(
        experiment.evaluation_results[0],
        frames=frames,
        predictions={"forces": force},
        references={"forces": np.zeros_like(force)},
        frame_indices=np.arange(2),
        atom_offsets=np.cumsum([0, *counts]),
    )
    (record,) = compute_metrics(
        replace(experiment, evaluation_results=(data,)), cutoff_angstrom=1
    )["surface_force_errors"]
    near, bulk = record.pooled.near_plane, record.pooled.far_from_plane
    assert (near.count, bulk.count) == (36, 27)
    assert near.values["rmse"] == pytest.approx(np.sqrt(5))
    assert bulk.values["mae"] == 1
    assert record.frames[0].planes is not None
    assert record.cutoff_angstrom == 1
    empty = record.frames[0].far_from_plane
    assert (
        empty.count == 0
        and empty.values == {}
        and empty.reason == "empty region"
    )


def test_cli_selects_one_attempt_and_replaces_atomically(
    saved_result: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select numerically by verified success and retain a snapshot after corruption.

    Parameters
    ----------
    saved_result : Path
        Completed manifest and outputs copied into each simulated attempt.
    tmp_path : Path
        Temporary store and metrics destination.
    monkeypatch : pytest.MonkeyPatch
        Sets the configured default bundle root for this command.
    """
    manifest = MLFFExperimentManifest.from_json_file(saved_result)
    experiment = manifest.load_results(base_dir=saved_result.parent)
    identity = str(experiment.bundle.mlff_train_bundle_id)
    root = tmp_path / "bundles"
    folder = root / "model" / "domain" / f"bundle__{identity}"
    for attempt_number in (9, 1000, 1001):
        dest = folder / f"attempt_{attempt_number:03d}"
        shutil.copytree(saved_result.parent, dest)
        job = JobRecord(
            bundle_id=identity,
            resource={},
            attempt_folder_name=dest.relative_to(root).as_posix(),
            computation_status="completed",
            collection_status=(
                "pending" if attempt_number == 1001 else "verified"
            ),
            downloaded_file_hashes={
                "results.json": file_sha256(dest / "results.json")
            },
        )
        (dest / "job.json").write_text(job.model_dump_json())
    chosen = load_latest_successful_result(folder)
    assert (
        chosen is not None
        and chosen.bundle.mlff_train_bundle_id
        == experiment.bundle.mlff_train_bundle_id
    )
    output = root / "metrics.jsonl"
    monkeypatch.setattr(
        "temper.entrypoints.compute_metrics.DEFAULT_BUNDLE_WRITE_ROOT",
        str(root),
    )
    with pytest.raises(SystemExit) as status:
        main(["compute_metrics", "--output", str(output)])
    assert status.value.code == 0
    (first,) = read_metrics(output)
    assert first.bundle_id == experiment.bundle.mlff_train_bundle_id
    assert first.attempt.endswith("attempt_1000")
    assert first.manifest_sha256 == file_sha256(
        folder / "attempt_1000" / "results.json"
    )
    assert first.metrics == compute_metrics(chosen)
    snapshot = output.read_bytes()
    assert write_metrics((first,), output) == 1
    assert output.read_bytes() == snapshot
    (folder / "attempt_1000" / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        write_metrics(iter_bundle_metrics(root), output)
    assert output.read_bytes() == snapshot


def test_statistics_validate_and_name_arbitrary_components() -> None:
    """Compute independent errors for named columns and reject ambiguous shapes."""
    matrix = np.array([[1.0, -2.0], [-3.0, 4.0]])
    values = _statistics(matrix, ("normal", "parallel")).values
    assert values["mae_normal"] == 2
    assert values["rmse_parallel"] == pytest.approx(np.sqrt(10))
    with pytest.raises(ValueError, match="two-dimensional"):
        _statistics(matrix.ravel())
    for invalid in (("x",), ("normal", "normal")):
        with pytest.raises(ValueError, match="component name"):
            _statistics(matrix, invalid)


def test_factory_validates_only_distances_used_by_metric() -> None:
    """Apply the vacuum threshold to slab detection and the cutoff to both regions."""
    assert (
        make_metric("force_errors", cutoff_angstrom=-2).unit == "eV/Angstrom"
    )
    assert (
        make_metric(
            "interface_force_errors", minimum_vacuum_angstrom=0
        ).cutoff_angstrom
        == 3
    )
    with pytest.raises(ValueError, match="minimum_vacuum"):
        make_metric(
            "surface_force_errors", minimum_vacuum_angstrom=float("inf")
        )
    with pytest.raises(ValueError, match="cutoff"):
        make_metric("interface_force_errors", cutoff_angstrom=0)
    with pytest.raises(ValueError, match="Unknown"):
        make_metric("unknown")


def test_standalone_attempt_selection(
    saved_result: Path, tmp_path: Path
) -> None:
    """Select a completed standalone attempt even after a later failed attempt.

    Parameters
    ----------
    saved_result : Path
        Complete runner output including original label references.
    tmp_path : Path
        Root for an independent local attempt history.
    """
    manifest = MLFFExperimentManifest.from_json_file(saved_result)
    experiment = manifest.load_results(base_dir=saved_result.parent)
    folder = tmp_path / f"bundle__{experiment.bundle.mlff_train_bundle_id}"
    failed = folder / "attempt_012"
    failed.mkdir(parents=True)
    (failed / "results.json").write_text('{"status":"failed"}')
    assert load_latest_successful_result(folder) is None
    shutil.copytree(saved_result.parent, folder / "attempt_009")
    result = load_latest_successful_result(folder)
    assert result is not None and result.manifest == manifest


def test_write_metrics_rejects_non_jsonl_and_read_metrics_rejects_blank_lines(
    tmp_path: Path,
) -> None:
    """Enforce .jsonl output extension and reject blank lines in JSONL files."""
    with pytest.raises(ValueError, match=r"\.jsonl"):
        write_metrics([], tmp_path / "metrics.json")

    blank_jsonl = tmp_path / "metrics.jsonl"
    blank_jsonl.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_metrics(blank_jsonl))


def test_interface_force_errors_end_to_end(
    saved_result: Path, tmp_path: Path
) -> None:
    """Compute interface_force_errors end-to-end through compute_metrics and iter_bundle_metrics."""
    from ase.io import write

    experiment = MLFFExperimentManifest.from_json_file(
        saved_result
    ).load_results(base_dir=saved_result.parent)
    points = [
        (x, y, z) for z in range(12) for x in (0, 1, 2) for y in (0, 1, 2)
    ]
    symbols = ["Li" if z < 6 else "Cl" for _, _, z in points]
    bilayer = Atoms(symbols, positions=points, cell=[3, 3, 12], pbc=True)
    n_atoms = len(bilayer)

    # Replace the first evaluation result with a 1-frame bilayer interface dataset.
    first = experiment.evaluation_results[0]
    forces_ref = np.zeros((n_atoms, 3), dtype=np.float64)
    forces_pred = np.zeros((n_atoms, 3), dtype=np.float64)
    _, interface_mask = detect_planes(bilayer, "interface", cutoff_angstrom=1.1)
    assert 0 < interface_mask.sum() < n_atoms
    forces_pred[interface_mask, 0] = 2.0
    forces_pred[~interface_mask, 0] = 10.0

    interface_eval = replace(
        first,
        frames=[bilayer],
        atom_offsets=np.array([0, n_atoms]),
        frame_indices=np.array([0]),
        references={
            "energies": np.array([0.0]),
            "forces": forces_ref,
            "stresses": np.zeros((1, 3, 3)),
        },
        predictions={
            "energies": np.array([0.0]),
            "forces": forces_pred,
            "stresses": np.zeros((1, 3, 3)),
        },
    )
    updated_unit = experiment.bundle.training_unit.model_copy(
        update={"required_metric_names": ("interface_force_errors",)}
    )
    updated_bundle = experiment.bundle.model_copy(
        update={"training_unit": updated_unit}
    )
    interface_experiment = replace(
        experiment,
        bundle=updated_bundle,
        evaluation_results=(interface_eval,),
    )

    metrics = compute_metrics(interface_experiment, cutoff_angstrom=1.1)
    assert set(metrics) == {"interface_force_errors"}
    row = metrics["interface_force_errors"][0]
    assert row.pooled.near_plane.count == int(interface_mask.sum())
    assert row.pooled.near_plane.values["mae_x"] == pytest.approx(2.0)
    assert row.pooled.far_from_plane.values["mae_x"] == pytest.approx(10.0)

    # Also verify via iter_bundle_metrics on a managed bundle folder.
    from temper.schemas.mlff_train_bundle import MLFFTrainBundle

    bilayer_with_props = bilayer.copy()
    bilayer_with_props.info["energy"] = 0.0
    bilayer_with_props.arrays["forces"] = forces_ref
    bilayer_with_props.info["stress"] = np.zeros(6)
    root = tmp_path / "bilayer_split"
    original = experiment.bundle.training_unit
    shutil.copytree(original.root_path / original.domain, root / original.domain)
    for name in original.dataset_sha256:
        write(root / original.domain / name, [bilayer_with_props], format="extxyz")
    bilayer_unit = make_test_unit(root, finetune=True).model_copy(
        update={"required_metric_names": ("interface_force_errors",)}
    )
    rebuilt_bundle = MLFFTrainBundle(
        training_unit=bilayer_unit,
        mlff_spec=experiment.bundle.mlff_spec,
        files=experiment.bundle.files,
    )

    managed_root = tmp_path / "managed_interface"
    bundle_dir = (
        managed_root
        / "mace__test-release"
        / "demo_domain"
        / f"bundle__{rebuilt_bundle.mlff_train_bundle_id}"
    )
    attempt_dir = bundle_dir / "attempt_001"
    shutil.copytree(saved_result.parent, attempt_dir)
    rebuilt_bundle.to_json_file(attempt_dir / "bundle.json")
    new_bundle_sha = file_sha256(attempt_dir / "bundle.json")
    manifest_data = json.loads((attempt_dir / "results.json").read_text())
    manifest_data["bundle_sha256"] = new_bundle_sha
    for entry in manifest_data["evaluation_manifests"]:
        pred_path = attempt_dir / entry["prediction_path"]
        np.savez_compressed(
            pred_path,
            energies=np.array([0.0]),
            forces=forces_pred,
            stresses=np.zeros((1, 3, 3)),
            atom_offsets=np.array([0, n_atoms]),
            frame_indices=np.array([0]),
        )
        entry["reference_sha256"] = bilayer_unit.dataset_sha256[entry["source_filename"]]
        entry["prediction_sha256"] = file_sha256(pred_path)
    (attempt_dir / "results.json").write_text(json.dumps(manifest_data))

    records = list(
        iter_bundle_metrics(managed_root, cutoff_angstrom=1.1)
    )
    assert len(records) == 1
    assert "interface_force_errors" in records[0].metrics
    assert (
        records[0]
        .metrics["interface_force_errors"][0]
        .pooled.near_plane.values["mae_x"]
        == pytest.approx(2.0)
    )


def test_unresolved_planar_geometry_raises_with_filename_and_frame_index(
    saved_result: Path,
) -> None:
    """Include source filename and frame index when surface/interface detection fails."""
    experiment = MLFFExperimentManifest.from_json_file(
        saved_result
    ).load_results(base_dir=saved_result.parent)
    updated_unit = experiment.bundle.training_unit.model_copy(
        update={"required_metric_names": ("surface_force_errors",)}
    )
    updated_bundle = experiment.bundle.model_copy(
        update={"training_unit": updated_unit}
    )
    # Bulk-like 1-atom cell has no vacuum gap >= 4 A -> unresolvable surface.
    first = experiment.evaluation_results[0]
    bulk_atom = Atoms("H", positions=[[0, 0, 0]], cell=[2, 2, 2], pbc=True)
    bulk_eval = replace(
        first,
        frames=[bulk_atom],
        atom_offsets=np.array([0, 1]),
        frame_indices=np.array([0]),
        references={
            "energies": np.array([0.0]),
            "forces": np.zeros((1, 3)),
            "stresses": np.zeros((1, 3, 3)),
        },
        predictions={
            "energies": np.array([0.0]),
            "forces": np.zeros((1, 3)),
            "stresses": np.zeros((1, 3, 3)),
        },
    )
    broken = replace(
        experiment, bundle=updated_bundle, evaluation_results=(bulk_eval,)
    )
    with pytest.raises(ValueError) as error:
        compute_metrics(broken)
    message = str(error.value)
    assert first.manifest.source_filename in message
    assert "frame 0" in message


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cutoff_angstrom": 0.0},
        {"cutoff_angstrom": -1.0},
        {"cutoff_angstrom": float("nan")},
        {"cutoff_angstrom": float("inf")},
        {"cutoff_angstrom": True},
        {"minimum_vacuum_angstrom": 0.0},
        {"minimum_vacuum_angstrom": -2.0},
        {"minimum_vacuum_angstrom": float("nan")},
        {"minimum_vacuum_angstrom": float("inf")},
        {"minimum_vacuum_angstrom": False},
    ],
)
def test_distance_options_validated_up_front_even_without_regional_metrics(
    saved_result: Path, tmp_path: Path, kwargs: dict[str, object]
) -> None:
    """Reject invalid cutoff/vacuum options eagerly in compute_metrics and iter_bundle_metrics."""
    experiment = MLFFExperimentManifest.from_json_file(
        saved_result
    ).load_results(base_dir=saved_result.parent)
    with pytest.raises(ValueError):
        compute_metrics(experiment, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        iter_bundle_metrics(tmp_path, **kwargs)  # type: ignore[arg-type]


def test_compute_metrics_cli_forwards_distance_options_and_logs_count(
    saved_result: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Forward --cutoff-angstrom and --minimum-vacuum-angstrom and log written count."""
    import temper.entrypoints.compute_metrics as cm_entrypoint

    captured: dict[str, object] = {}
    original_iter = cm_entrypoint.iter_bundle_metrics

    def spy_iter(
        bundle_root,
        *,
        cutoff_angstrom: float = 4.0,
        minimum_vacuum_angstrom: float = 4.0,
    ):
        captured["cutoff_angstrom"] = cutoff_angstrom
        captured["minimum_vacuum_angstrom"] = minimum_vacuum_angstrom
        return original_iter(
            bundle_root,
            cutoff_angstrom=cutoff_angstrom,
            minimum_vacuum_angstrom=minimum_vacuum_angstrom,
        )

    monkeypatch.setattr(cm_entrypoint, "iter_bundle_metrics", spy_iter)
    manifest = MLFFExperimentManifest.from_json_file(saved_result)
    experiment = manifest.load_results(base_dir=saved_result.parent)
    managed_root = tmp_path / "managed_cli"
    attempt_dir = (
        managed_root
        / "mace__test-release"
        / "demo_domain"
        / f"bundle__{experiment.bundle.mlff_train_bundle_id}"
        / "attempt_001"
    )
    shutil.copytree(saved_result.parent, attempt_dir)
    output_file = tmp_path / "out.jsonl"

    with pytest.raises(SystemExit) as exited:
        main(
            [
                "compute_metrics",
                "--bundle-root",
                str(managed_root),
                "--output",
                str(output_file),
                "--cutoff-angstrom",
                "3.25",
                "--minimum-vacuum-angstrom",
                "5.5",
            ]
        )
    assert exited.value.code == 0
    assert captured == {
        "cutoff_angstrom": 3.25,
        "minimum_vacuum_angstrom": 5.5,
    }
    written = list(read_metrics(output_file))
    assert len(written) > 0
    assert f"Wrote {len(written)} metric record(s)" in capsys.readouterr().err


def test_detect_planes_handles_tiny_negative_modulo_underflow() -> None:
    """Clamp float modulo wrap-around edge case (-1e-17 % 1.0 == 1.0) into [0, period)."""
    points = [
        (x, y, z - (1e-17 if z == 0 else 0.0))
        for z in range(12)
        for x in (0, 1, 2)
        for y in (0, 1, 2)
    ]
    symbols = ["Li" if z < 6 else "Cl" for _, _, z in points]
    slab = Atoms(symbols, positions=points, cell=[3, 3, 22], pbc=True)
    planes, mask = detect_planes(slab, "surface", cutoff_angstrom=1.1)
    assert all(0.0 <= p < 22.0 for p in planes.offsets_angstrom)
    assert 0 < mask.sum() < len(slab)

    bilayer = Atoms(symbols, positions=points, cell=[3, 3, 12], pbc=True)
    iface_planes, iface_mask = detect_planes(
        bilayer, "interface", cutoff_angstrom=1.1
    )
    assert all(0.0 <= p < 12.0 for p in iface_planes.offsets_angstrom)
    assert 0 < iface_mask.sum() < len(bilayer)
