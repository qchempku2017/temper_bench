"""Elapsed training and evaluation time per atom."""

from __future__ import annotations

from temper.mlff.spec_builders import mlff_spec_builder_factory
from temper.result_analysis.base import BaseMetric
from temper.schemas.metrics import EvaluationTiming, TrainingTiming
from temper.schemas.mlff_experiment_result import MLFFExperimentResult


@BaseMetric.register("training_time_per_atom")
class TrainingTimePerAtom(BaseMetric):
    """Normalize training wall time by configured epochs times training atoms.

    Divides the adapter's measured ``training_wall_time_seconds`` by the
    product of the backend's configured epoch count and the training dataset's
    total atom count (``train_n_atoms``). Zero-shot experiments (where no
    training call ran and ``training_wall_time_seconds`` is ``None``) produce
    a record with ``atom_presentations=0``, ``epochs=None``,
    ``seconds_per_atom=None``, and ``reason=manifest.training_status``.
    """

    def compute(
        self, experiment: MLFFExperimentResult
    ) -> tuple[TrainingTiming, ...]:
        """Measure training wall time per approximate atom presentation.

        Parameters
        ----------
        experiment : MLFFExperimentResult
            Loaded experiment result with native training parameters and
            measured training duration.

        Returns
        -------
        tuple[TrainingTiming, ...]
            Single-element tuple containing the training timing measurement
            (or recorded status reason when training was not performed).

        Raises
        ------
        ValueError
            If training ran but the configured epoch count or training atom
            count is missing or non-positive.
        """
        training_unit = experiment.bundle.training_unit
        duration = experiment.manifest.training_wall_time_seconds
        if duration is None:
            return (
                TrainingTiming(
                    atom_presentations=0,
                    reason=experiment.manifest.training_status,
                ),
            )
        spec = experiment.bundle.mlff_spec
        epoch_key = mlff_spec_builder_factory(spec.mlff_type).epoch_key
        epochs = (spec.training_parameters or {}).get(epoch_key)
        if (
            isinstance(epochs, bool)
            or not isinstance(epochs, int)
            or epochs <= 0
            or training_unit.train_n_atoms <= 0
        ):
            raise ValueError(
                f"Expected positive training atom and epoch counts"
                f" ({epoch_key})."
            )
        atom_presentations = epochs * training_unit.train_n_atoms
        return (
            TrainingTiming(
                atom_presentations=atom_presentations,
                epochs=epochs,
                seconds_per_atom=duration / atom_presentations,
            ),
        )


@BaseMetric.register("evaluation_time_per_atom")
class EvaluationTimePerAtom(BaseMetric):
    """Normalize each dataset's evaluation wall time by its total atom count.

    Divides each evaluated dataset's ``wall_time_seconds`` (which includes
    input hashing, structure reading, calculator prediction, and array
    assembly, but excludes calculator construction and ``.npz`` writing) by
    the sum of atoms across all evaluated frames in that dataset.
    """

    def compute(
        self, experiment: MLFFExperimentResult
    ) -> tuple[EvaluationTiming, ...]:
        """Compute evaluation wall time per atom for each evaluated dataset.

        Parameters
        ----------
        experiment : MLFFExperimentResult
            Loaded experiment with aligned prediction arrays and per-dataset
            evaluation durations.

        Returns
        -------
        tuple[EvaluationTiming, ...]
            One timing measurement per evaluated dataset in manifest order.

        Raises
        ------
        ValueError
            If an evaluated dataset has a non-positive total atom count.
        """
        results = []
        for evaluation_result in experiment.evaluation_results:
            manifest = evaluation_result.manifest
            atom_count = int(evaluation_result.atom_offsets[-1])
            if atom_count <= 0:
                raise ValueError(
                    f"Invalid evaluated atom count for"
                    f" {manifest.dataset_id}: {atom_count}"
                )
            wall_time_seconds = manifest.wall_time_seconds
            results.append(
                EvaluationTiming(
                    dataset_role=manifest.dataset_role,
                    source_filename=manifest.source_filename,
                    source_group_name=manifest.source_group_name,
                    atom_count=atom_count,
                    seconds_per_atom=(
                        None
                        if wall_time_seconds is None
                        else wall_time_seconds / atom_count
                    ),
                )
            )
        return tuple(results)
