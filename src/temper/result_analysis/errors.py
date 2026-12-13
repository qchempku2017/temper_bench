"""Per-frame and pooled errors for energies, forces and stresses."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar, Literal, Self

import numpy as np
from numpy.typing import NDArray

from temper.result_analysis.base import BaseMetric
from temper.result_analysis.regions import detect_planes
from temper.schemas.metrics import (
    DatasetErrors,
    ErrorStatistics,
    RegionalForceErrors,
    RegionalFrameErrors,
    RegionErrors,
)
from temper.schemas.mlff_experiment_result import (
    MLFFEvaluationResult,
    MLFFExperimentResult,
)
from temper.utils.defaults import (
    DEFAULT_MINIMUM_VACUUM_ANGSTROM,
    DEFAULT_PLANE_CUTOFF_ANGSTROM,
)

# Row and column indices extracting the 6 independent Voigt components
# (xx, yy, zz, yz, xz, xy) from a symmetric (N_frames, 3, 3) stress tensor.
_VOIGT_ROW_INDICES = (0, 1, 2, 1, 0, 0)
_VOIGT_COLUMN_INDICES = (0, 1, 2, 2, 2, 1)


def _statistics(
    residuals: NDArray[np.float64],
    component_names: tuple[str, ...] | None = None,
) -> ErrorStatistics:
    """Reduce a 2D matrix of prediction-minus-reference residual values.

    Parameters
    ----------
    residuals : numpy.ndarray
        Two-dimensional float array of shape ``(n_observations, n_components)``
        where rows are observations (frames for energy and stress, atoms for
        forces) and columns are components in the same physical unit.
    component_names : tuple[str, ...] or None, optional
        One distinct name per column for additional per-column MAE and RMSE
        entries (stored as ``"mae_<name>"`` and ``"rmse_<name>"``). When
        ``None``, only the overall ``"mae"`` and ``"rmse"`` pooled equally
        across all matrix entries are reported.

    Returns
    -------
    ErrorStatistics
        Observation count (``len(residuals)``) and error dictionary. An empty
        residual matrix (``len(residuals) == 0``) returns ``count=0``,
        ``values={}``, and ``reason="empty region"``.

    Raises
    ------
    ValueError
        If ``residuals`` is not two-dimensional with at least one column, or
        ``component_names`` does not contain one unique name per column.
    """
    if residuals.ndim != 2 or residuals.shape[1] == 0:
        raise ValueError(
            "Expected a two-dimensional residual array with at least one"
            " column."
        )
    if component_names is not None and (
        len(component_names) != residuals.shape[1]
        or len(set(component_names)) != len(component_names)
    ):
        raise ValueError(
            "Expected one distinct component name per residual column."
        )
    if not len(residuals):
        return ErrorStatistics(count=0, values={}, reason="empty region")
    absolute = np.abs(residuals)
    squared = np.square(residuals)
    values = {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(squared.mean())),
    }
    if component_names is not None:
        for name, mae, rmse in zip(
            component_names,
            absolute.mean(axis=0),
            np.sqrt(squared.mean(axis=0)),
            strict=True,
        ):
            values[f"mae_{name}"] = float(mae)
            values[f"rmse_{name}"] = float(rmse)
    return ErrorStatistics(count=len(residuals), values=values)


class _PropertyErrors(BaseMetric):
    """Calculate per-frame and pooled dataset statistics from property residuals.

    Attributes
    ----------
    unit : str
        Physical unit reported for the property's error statistics.
    component_names : tuple[str, ...] or None
        Optional distinct labels for each residual column.
    """

    unit: ClassVar[str]
    component_names: ClassVar[tuple[str, ...] | None] = None

    @staticmethod
    @abstractmethod
    def _frame_residuals(
        evaluation_result: MLFFEvaluationResult,
    ) -> tuple[NDArray[np.float64], ...]:
        """Extract one 2D residual matrix per evaluated frame.

        Parameters
        ----------
        evaluation_result : MLFFEvaluationResult
            Aligned reference labels, predictions, and atom offsets for one
            evaluated dataset file.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            Residual matrices in exported frame order, or an empty tuple when
            optional reference labels (such as stress) are unavailable.
        """

    def compute(
        self, experiment: MLFFExperimentResult
    ) -> tuple[DatasetErrors, ...]:
        """Calculate per-frame and pooled errors for each evaluated dataset.

        Parameters
        ----------
        experiment : MLFFExperimentResult
            Completed experiment with aligned predictions and reference labels.

        Returns
        -------
        tuple[DatasetErrors, ...]
            One record per evaluated dataset in manifest order. Pooled
            statistics weight each observation row equally. Unavailable
            reference stress is recorded with ``count=0``, ``values={}``, and
            ``reason="reference labels unavailable"``.
        """
        results = []
        for evaluation_result in experiment.evaluation_results:
            frame_matrices = self._frame_residuals(evaluation_result)
            pooled = (
                _statistics(
                    np.concatenate(frame_matrices), self.component_names
                )
                if frame_matrices
                else ErrorStatistics(
                    count=0, values={}, reason="reference labels unavailable"
                )
            )
            manifest = evaluation_result.manifest
            results.append(
                DatasetErrors(
                    dataset_role=manifest.dataset_role,
                    source_group_name=manifest.source_group_name,
                    source_filename=manifest.source_filename,
                    unit=self.unit,
                    pooled=pooled,
                    frames=tuple(
                        _statistics(frame_matrix, self.component_names)
                        for frame_matrix in frame_matrices
                    ),
                )
            )
        return tuple(results)


@BaseMetric.register("energy_errors")
class EnergyErrors(_PropertyErrors):
    """Compare total energies per atom with equal weight for each frame.

    Each frame's total energy residual ``E_pred - E_ref`` is divided by that
    frame's atom count before computing frame and dataset-pooled MAE and RMSE
    in ``eV/atom``.

    Attributes
    ----------
    unit : str
        Physical unit for energy residuals (``"eV/atom"``).
    component_names : tuple[str, ...] or None
        ``None``; energy residuals have a single scalar column per frame.
    """

    unit = "eV/atom"

    @staticmethod
    def _frame_residuals(
        evaluation_result: MLFFEvaluationResult,
    ) -> tuple[NDArray[np.float64], ...]:
        """Extract energy residuals in eV/atom for each evaluated frame.

        Parameters
        ----------
        evaluation_result : MLFFEvaluationResult
            Reference and predicted energy values for one evaluated file.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            One ``(1, 1)`` residual matrix per frame.
        """
        errors = (
            evaluation_result.predictions["energies"]
            - evaluation_result.references["energies"]
        ) / np.diff(evaluation_result.atom_offsets)
        return tuple(row.reshape(1, 1) for row in errors)


@BaseMetric.register("force_errors")
class ForceErrors(_PropertyErrors):
    """Compare atomic forces per Cartesian axis and pooled across all axes.

    Observation ``count`` is the number of atoms, while overall ``"mae"`` and
    ``"rmse"`` pool equally over all ``3 * count`` Cartesian force components
    and ``"mae_x"``, ``"mae_y"``, ``"mae_z"``, ``"rmse_x"``, ``"rmse_y"``,
    ``"rmse_z"`` pool over the ``count`` components along each axis.

    Attributes
    ----------
    unit : str
        Physical unit for force residuals (``"eV/Angstrom"``).
    component_names : tuple[str, ...]
        Cartesian axis names ``("x", "y", "z")``.
    """

    unit = "eV/Angstrom"
    component_names = ("x", "y", "z")

    @staticmethod
    def _frame_residuals(
        evaluation_result: MLFFEvaluationResult,
    ) -> tuple[NDArray[np.float64], ...]:
        """Extract force residuals in eV/Angstrom for each evaluated frame.

        Parameters
        ----------
        evaluation_result : MLFFEvaluationResult
            Reference and predicted force values for one evaluated file.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            One ``(n_frame_atoms, 3)`` residual matrix per frame.
        """
        errors = (
            evaluation_result.predictions["forces"]
            - evaluation_result.references["forces"]
        )
        return tuple(np.split(errors, evaluation_result.atom_offsets[1:-1]))


@BaseMetric.register("stress_errors")
class StressErrors(_PropertyErrors):
    """Compare the six independent Voigt stress components with equal weights.

    Extracts ``(xx, yy, zz, yz, xz, xy)`` from each frame's symmetric ``(3, 3)``
    stress residual tensor so off-diagonal shear components are weighted once
    rather than twice. Observation ``count`` is the number of frames, and
    ``"mae"`` and ``"rmse"`` pool equally across all ``6 * count`` Voigt
    components in ``eV/Angstrom^3``.

    Attributes
    ----------
    unit : str
        Physical unit for stress residuals (``"eV/Angstrom^3"``).
    component_names : tuple[str, ...] or None
        ``None``; the six Voigt stress components are pooled equally.
    """

    unit = "eV/Angstrom^3"

    @staticmethod
    def _frame_residuals(
        evaluation_result: MLFFEvaluationResult,
    ) -> tuple[NDArray[np.float64], ...]:
        """Extract Voigt stress residuals in eV/Angstrom^3 for each frame.

        Parameters
        ----------
        evaluation_result : MLFFEvaluationResult
            Reference and predicted stress tensors for one evaluated file.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            One ``(1, 6)`` Voigt residual matrix per frame, or an empty tuple
            if reference stress labels are unavailable.
        """
        if "stresses" not in evaluation_result.references:
            return ()
        errors = (
            evaluation_result.predictions["stresses"]
            - evaluation_result.references["stresses"]
        )
        voigt = errors[:, _VOIGT_ROW_INDICES, _VOIGT_COLUMN_INDICES]
        return tuple(row.reshape(1, 6) for row in voigt)


class _RegionalForceErrors(BaseMetric):
    """Classify atoms by distance to detected planes before pooling force errors.

    Parameters
    ----------
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive distance threshold from either detected
        plane in angstroms.

    Attributes
    ----------
    boundary : Literal["surface", "interface"]
        Planar boundary type detected independently in each frame.
    cutoff_angstrom : float
        Inclusive distance from either plane used to classify near-plane atoms.
    minimum_vacuum_angstrom : float or None
        Minimum vacuum gap in angstroms for surface detection, or ``None`` for
        chemical interfaces.
    """

    boundary: ClassVar[Literal["surface", "interface"]]
    cutoff_angstrom: float
    minimum_vacuum_angstrom: float | None = None

    def __init__(
        self, cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM
    ) -> None:
        """Initialize the regional force error calculator with a distance cutoff.

        Parameters
        ----------
        cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
            Positive finite distance threshold from detected planes, in
            angstroms.

        Raises
        ------
        ValueError
            If ``cutoff_angstrom`` is not positive and finite.
        """
        if not np.isfinite(cutoff_angstrom) or cutoff_angstrom <= 0:
            raise ValueError("cutoff_angstrom must be positive and finite.")
        self.cutoff_angstrom = cutoff_angstrom

    def compute(
        self, experiment: MLFFExperimentResult
    ) -> tuple[RegionalForceErrors, ...]:
        """Calculate regional force statistics for each evaluated dataset file.

        Parameters
        ----------
        experiment : MLFFExperimentResult
            Loaded experiment with reference structures and aligned Cartesian
            force predictions.

        Returns
        -------
        tuple[RegionalForceErrors, ...]
            One record per evaluated dataset containing per-frame detected
            plane geometries, regional atom counts, and dataset-pooled force
            error statistics for ``near_plane`` and ``far_from_plane`` atoms.

        Raises
        ------
        ValueError
            If any frame in an evaluated dataset lacks an unambiguous
            supported planar boundary (error message includes the source
            filename and zero-based frame index).
        """
        results = []
        component_names = ForceErrors.component_names
        minimum_vacuum = (
            self.minimum_vacuum_angstrom
            if self.minimum_vacuum_angstrom is not None
            else DEFAULT_MINIMUM_VACUUM_ANGSTROM
        )
        for evaluation_result in experiment.evaluation_results:
            manifest = evaluation_result.manifest
            near_parts: list[NDArray[np.float64]] = []
            far_parts: list[NDArray[np.float64]] = []
            frames: list[RegionalFrameErrors] = []
            residuals = ForceErrors._frame_residuals(evaluation_result)
            for index, (frame, forces) in enumerate(
                zip(evaluation_result.frames, residuals, strict=True)
            ):
                try:
                    planes, is_near_plane = detect_planes(
                        frame,
                        self.boundary,
                        cutoff_angstrom=self.cutoff_angstrom,
                        minimum_vacuum_angstrom=minimum_vacuum,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"{manifest.source_filename}, frame {index}: {error}"
                    ) from error
                near_parts.append(forces[is_near_plane])
                far_parts.append(forces[~is_near_plane])
                frames.append(
                    RegionalFrameErrors(
                        planes=planes,
                        near_plane=_statistics(
                            near_parts[-1], component_names
                        ),
                        far_from_plane=_statistics(
                            far_parts[-1], component_names
                        ),
                    )
                )
            near_all = (
                np.concatenate(near_parts)
                if near_parts
                else np.empty((0, 3), dtype=np.float64)
            )
            far_all = (
                np.concatenate(far_parts)
                if far_parts
                else np.empty((0, 3), dtype=np.float64)
            )
            results.append(
                RegionalForceErrors(
                    dataset_role=manifest.dataset_role,
                    source_group_name=manifest.source_group_name,
                    source_filename=manifest.source_filename,
                    frames=tuple(frames),
                    cutoff_angstrom=self.cutoff_angstrom,
                    minimum_vacuum_angstrom=self.minimum_vacuum_angstrom,
                    pooled=RegionErrors(
                        near_plane=_statistics(near_all, component_names),
                        far_from_plane=_statistics(far_all, component_names),
                    ),
                )
            )
        return tuple(results)


@BaseMetric.register("interface_force_errors")
class InterfaceForceErrors(_RegionalForceErrors):
    """Measure force errors near and far from a two-phase chemical interface.

    Parameters
    ----------
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive distance from either interface plane in
        angstroms (default 3.0 Å).

    Attributes
    ----------
    boundary : Literal["interface"]
        Planar boundary type (``"interface"``).
    cutoff_angstrom : float
        Distance used to identify atoms near either interface plane.
    minimum_vacuum_angstrom : None
        Unused for chemical interfaces (always ``None``).
    """

    boundary = "interface"

    @classmethod
    def from_options(cls, **options: Any) -> Self:
        """Instantiate an interface force error metric from shared options.

        Parameters
        ----------
        **options : Any
            Shared option keyword arguments; consumes ``cutoff_angstrom``
            when provided and ignores unrelated options.

        Returns
        -------
        Self
            Configured ``InterfaceForceErrors`` instance.

        Raises
        ------
        ValueError
            If ``cutoff_angstrom`` is not positive and finite.
        """
        return cls(
            cutoff_angstrom=options.get(
                "cutoff_angstrom", DEFAULT_PLANE_CUTOFF_ANGSTROM
            )
        )


@BaseMetric.register("surface_force_errors")
class SurfaceForceErrors(_RegionalForceErrors):
    """Measure force errors near and far from vacuum-separated slab surfaces.

    Parameters
    ----------
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive distance from either slab termination plane
        in angstroms (default 3.0 Å).
    minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
        Positive finite minimum qualifying vacuum gap in angstroms (default
        6.0 Å).

    Attributes
    ----------
    boundary : Literal["surface"]
        Planar boundary type (``"surface"``).
    cutoff_angstrom : float
        Inclusive distance from either surface plane used to classify
        near-surface atoms.
    minimum_vacuum_angstrom : float
        Minimum vacuum gap required to detect a slab surface in each frame.
    """

    boundary = "surface"

    def __init__(
        self,
        cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM,
        minimum_vacuum_angstrom: float = DEFAULT_MINIMUM_VACUUM_ANGSTROM,
    ) -> None:
        """Initialize surface force error calculation with cutoff and vacuum gap.

        Parameters
        ----------
        cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
            Inclusive near-surface distance in angstroms.
        minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
            Minimum vacuum gap required to detect a slab surface in angstroms.

        Raises
        ------
        ValueError
            If ``cutoff_angstrom`` or ``minimum_vacuum_angstrom`` is not
            positive and finite.
        """
        super().__init__(cutoff_angstrom)
        if (
            not np.isfinite(minimum_vacuum_angstrom)
            or minimum_vacuum_angstrom <= 0
        ):
            raise ValueError(
                "minimum_vacuum_angstrom must be positive and finite."
            )
        self.minimum_vacuum_angstrom = minimum_vacuum_angstrom

    @classmethod
    def from_options(cls, **options: Any) -> Self:
        """Instantiate a surface force error metric from shared options.

        Parameters
        ----------
        **options : Any
            Shared option keyword arguments; consumes ``cutoff_angstrom`` and
            ``minimum_vacuum_angstrom`` when provided and ignores unrelated
            options.

        Returns
        -------
        Self
            Configured ``SurfaceForceErrors`` instance.

        Raises
        ------
        ValueError
            If ``cutoff_angstrom`` or ``minimum_vacuum_angstrom`` is not
            positive and finite.
        """
        return cls(
            cutoff_angstrom=options.get(
                "cutoff_angstrom", DEFAULT_PLANE_CUTOFF_ANGSTROM
            ),
            minimum_vacuum_angstrom=options.get(
                "minimum_vacuum_angstrom", DEFAULT_MINIMUM_VACUUM_ANGSTROM
            ),
        )
