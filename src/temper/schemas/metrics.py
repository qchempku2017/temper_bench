"""Portable timing and error measurements for evaluated MLFF bundles."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import ConfigDict, Field

from temper.schemas.base import FiniteFloat, MSONableModel
from temper.schemas.planes import FramePlanes


class ErrorStatistics(MSONableModel):
    """Summarize prediction-minus-reference residuals in the dataset's unit.

    Parameters
    ----------
    count : int
        Number of observations included in the reduction (non-negative). For
        energies and stresses, ``count`` is the number of frames; for forces,
        ``count`` is the number of atoms in the frame, dataset, or spatial
        region.
    values : dict[str, FiniteFloat]
        Pooled error statistics keyed by statistic name. Always includes
        ``"mae"`` and ``"rmse"`` when ``count > 0`` (pooling all residual
        matrix entries equally: 1 per frame for energy, 3 Cartesian components
        per atom for forces, or 6 independent Voigt components per frame for
        stress). Force metrics additionally include per-axis keys
        ``"mae_x"``, ``"mae_y"``, ``"mae_z"``, ``"rmse_x"``, ``"rmse_y"``,
        and ``"rmse_z"``. Empty when ``count == 0``.
    reason : str or None, default None
        Explanation when ``count == 0`` and ``values`` is empty (for example,
        ``"empty region"`` when no atoms fall into a spatial selection, or
        ``"reference labels unavailable"`` when a dataset lacks reference
        stress labels). ``None`` when observations are present.

    Attributes
    ----------
    count : int
        Number of frames for energy or stress, or number of atoms for forces.
    values : dict[str, FiniteFloat]
        Pooled MAE and RMSE, plus named component statistics when applicable.
    reason : str or None
        Reason for absent statistics when no observations are available.
    """

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=0)
    values: dict[str, FiniteFloat]
    reason: str | None = None


class RegionErrors(MSONableModel):
    """Compare force error statistics between near-plane and far-from-plane atoms.

    Parameters
    ----------
    near_plane : ErrorStatistics
        Force error statistics for atoms within the inclusive distance cutoff
        of either detected surface or interface plane.
    far_from_plane : ErrorStatistics
        Force error statistics for all remaining (bulk/interior) atoms outside
        the cutoff.

    Attributes
    ----------
    near_plane : ErrorStatistics
        Atoms within the inclusive cutoff of either detected plane.
    far_from_plane : ErrorStatistics
        All remaining atoms.
    """

    model_config = ConfigDict(extra="forbid")

    near_plane: ErrorStatistics
    far_from_plane: ErrorStatistics


class RegionalFrameErrors(RegionErrors):
    """Record regional force error summaries and detected planes for one frame.

    Parameters
    ----------
    near_plane : ErrorStatistics
        Force error statistics for atoms in this frame within the inclusive
        cutoff of either detected plane.
    far_from_plane : ErrorStatistics
        Force error statistics for all remaining atoms in this frame.
    planes : FramePlanes
        Planar boundary normal and plane offsets detected independently in
        this reference frame.

    Attributes
    ----------
    planes : FramePlanes
        Geometry detected independently in this reference frame.
    """

    planes: FramePlanes


class DatasetMeasurement(MSONableModel):
    """Identify one evaluated dataset within an MLFF experiment.

    Parameters
    ----------
    dataset_role : Literal["train", "test"]
        Role of the dataset in the experiment: ``"train"`` for the bundle's
        training set or ``"test"`` for a held-out test set.
    source_filename : str
        Original split dataset filename relative to the split domain directory
        (using POSIX forward slashes if in a subdirectory).
    source_group_name : str
        Name of the domain group from which this dataset was exported.

    Attributes
    ----------
    dataset_role : Literal["train", "test"]
        Whether the dataset was used for fitting or held out for testing.
    source_filename : str
        Original filename relative to the split domain, including any
        subdirectory.
    source_group_name : str
        Group from which this dataset was exported.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_role: Literal["train", "test"]
    source_filename: str
    source_group_name: str


class DatasetErrors(DatasetMeasurement):
    """Store per-frame error statistics and the pooled summary for one dataset.

    Parameters
    ----------
    dataset_role : Literal["train", "test"]
        Whether the dataset was used for fitting or held out for testing.
    source_filename : str
        Original split dataset filename relative to the split domain directory.
    source_group_name : str
        Group from which this dataset was exported.
    kind : Literal["errors"], default "errors"
        Discriminator tag identifying standard dataset error records in JSONL
        output.
    unit : str
        Physical unit shared by all reported error values (``"eV/atom"`` for
        energy, ``"eV/Angstrom"`` for force, or ``"eV/Angstrom^3"`` for
        stress).
    frames : tuple[ErrorStatistics, ...]
        Per-frame error statistics in exported frame order. Empty when
        reference stress labels are unavailable for the dataset.
    pooled : ErrorStatistics
        Error statistics pooled across all observations in the dataset
        (weighting each frame equally for energy and stress, and each atom
        equally for force).

    Attributes
    ----------
    kind : Literal["errors"]
        Identifies this result shape in serialized JSONL records.
    unit : str
        Physical unit shared by all reported errors.
    frames : tuple[ErrorStatistics, ...]
        Measurements in exported frame order. Empty when stress is unavailable.
    pooled : ErrorStatistics
        Statistics pooled across all observations in the dataset.
    """

    kind: Literal["errors"] = "errors"
    unit: str
    frames: tuple[ErrorStatistics, ...]
    pooled: ErrorStatistics


class RegionalForceErrors(DatasetMeasurement):
    """Store regional force errors and classification thresholds for one dataset.

    Parameters
    ----------
    dataset_role : Literal["train", "test"]
        Whether the dataset was used for fitting or held out for testing.
    source_filename : str
        Original split dataset filename relative to the split domain directory.
    source_group_name : str
        Group from which this dataset was exported.
    kind : Literal["regional_errors"], default "regional_errors"
        Discriminator tag identifying regional force error records in JSONL
        output.
    unit : Literal["eV/Angstrom"], default "eV/Angstrom"
        Physical force unit shared by near-plane and far-from-plane selections.
    cutoff_angstrom : FiniteFloat
        Positive finite inclusive distance threshold from either detected plane
        in angstroms used to classify near-plane atoms.
    minimum_vacuum_angstrom : FiniteFloat or None, default None
        Positive finite minimum vacuum gap in angstroms used to detect slab
        terminations for ``surface_force_errors``, or ``None`` for
        ``interface_force_errors``.
    frames : tuple[RegionalFrameErrors, ...]
        Per-frame detected plane geometry and regional force summaries in
        exported frame order.
    pooled : RegionErrors
        Force error statistics pooled across all frames in the dataset
        separately for ``near_plane`` and ``far_from_plane`` atoms.

    Attributes
    ----------
    kind : Literal["regional_errors"]
        Identifies regional results in serialized JSONL records.
    unit : Literal["eV/Angstrom"]
        Force unit for both atom selections.
    cutoff_angstrom : FiniteFloat
        Inclusive near-plane distance in angstroms.
    minimum_vacuum_angstrom : FiniteFloat or None
        Required vacuum gap in angstroms for slabs, or ``None`` for chemical
        interfaces.
    frames : tuple[RegionalFrameErrors, ...]
        Plane geometry and both summaries in exported frame order.
    pooled : RegionErrors
        Force statistics pooled across frames for each region.
    """

    kind: Literal["regional_errors"] = "regional_errors"
    unit: Literal["eV/Angstrom"] = "eV/Angstrom"
    cutoff_angstrom: FiniteFloat = Field(gt=0)
    minimum_vacuum_angstrom: FiniteFloat | None = Field(default=None, gt=0)
    frames: tuple[RegionalFrameErrors, ...]
    pooled: RegionErrors


class TrainingTiming(MSONableModel):
    """Record training wall time normalized by approximate atom presentations.

    Parameters
    ----------
    kind : Literal["training_timing"], default "training_timing"
        Discriminator tag identifying training timing records in JSONL output.
    epochs : int or None, default None
        Configured positive epoch count when training was executed, or ``None``
        when training was skipped (for example, zero-shot evaluation).
    atom_presentations : int
        Total training atoms multiplied by ``epochs`` when training ran, or
        ``0`` when training timing is unavailable.
    seconds_per_atom : FiniteFloat or None, default None
        Measured training-call wall time in seconds divided by
        ``atom_presentations``, or ``None`` when training did not run.
    reason : str or None, default None
        Recorded training status (such as ``"not_applicable"`` for zero-shot
        bundles) when ``seconds_per_atom`` is ``None``.

    Attributes
    ----------
    kind : Literal["training_timing"]
        Identifies training timing records.
    epochs : int or None
        Configured epochs when a duration is available.
    atom_presentations : int
        Training atoms multiplied by epochs, or zero for absent timing.
    seconds_per_atom : FiniteFloat or None
        Training-call duration divided by atom presentations, if measured.
    reason : str or None
        Recorded training status when timing is unavailable.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["training_timing"] = "training_timing"
    epochs: int | None = Field(default=None, gt=0)
    atom_presentations: int = Field(ge=0)
    seconds_per_atom: FiniteFloat | None = Field(default=None, ge=0)
    reason: str | None = None


class EvaluationTiming(DatasetMeasurement):
    """Record evaluation wall time per atom for one complete dataset.

    Parameters
    ----------
    dataset_role : Literal["train", "test"]
        Whether the dataset was used for fitting or held out for testing.
    source_filename : str
        Original split dataset filename relative to the split domain directory.
    source_group_name : str
        Group from which this dataset was exported.
    kind : Literal["evaluation_timing"], default "evaluation_timing"
        Discriminator tag identifying evaluation timing records in JSONL
        output.
    atom_count : int
        Positive total number of atoms summed across all evaluated frames in
        this dataset.
    seconds_per_atom : FiniteFloat or None, default None
        Measured dataset evaluation wall time in seconds divided by
        ``atom_count``, or ``None`` if duration was not recorded.

    Attributes
    ----------
    kind : Literal["evaluation_timing"]
        Identifies evaluation timing records.
    atom_count : int
        Total atoms across evaluated frames.
    seconds_per_atom : FiniteFloat or None
        Duration in seconds divided by ``atom_count``, or ``None`` if
        unmeasured.
    """

    kind: Literal["evaluation_timing"] = "evaluation_timing"
    atom_count: int = Field(gt=0)
    seconds_per_atom: FiniteFloat | None = Field(default=None, ge=0)


MetricResult = Annotated[
    DatasetErrors | RegionalForceErrors | TrainingTiming | EvaluationTiming,
    Field(discriminator="kind"),
]


class ExperimentMetrics(MSONableModel):
    """Index all computed benchmark metrics for one successful bundle attempt.

    Parameters
    ----------
    schema_version : Literal[1], default 1
        Format version for serialized JSONL metric records.
    bundle_id : UUID
        Deterministic UUID of the evaluated ``MLFFTrainBundle``.
    domain : str
        Material domain identifier of the bundle's training unit.
    training_group : str
        Group within ``domain`` that supplied the training split.
    attempt : str
        POSIX path of the selected attempt directory relative to the bundle
        root (for example,
        ``"mace__MACE-MP-0a/Si/bundle__<uuid>/attempt_001"``).
    manifest_sha256 : str
        Lowercase 64-character hexadecimal SHA-256 digest of the selected
        attempt's ``results.json`` manifest file.
    metrics : dict[str, tuple[MetricResult, ...]]
        Computed measurement tuples keyed by registered metric name.

    Attributes
    ----------
    schema_version : Literal[1]
        Format version.
    bundle_id : UUID
        Identity of the evaluated experiment.
    domain : str
        Domain of the training unit.
    training_group : str
        Group that supplied the training split.
    attempt : str
        Selected attempt directory relative to the bundle root.
    manifest_sha256 : str
        SHA-256 digest of the runner manifest used for these measurements.
    metrics : dict[str, tuple[MetricResult, ...]]
        Measurements indexed by registered metric name.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    bundle_id: UUID
    domain: str
    training_group: str
    attempt: str
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics: dict[str, tuple[MetricResult, ...]]
