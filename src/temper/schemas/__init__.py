"""Public persisted schemas for TEMPER data and local MLFF
experiments.

Split and grouping schemas are loaded lazily on attribute access so
lightweight MLFF runtime entrypoints do not import ``temper.schemas.split``
or preprocessing-oriented modules eagerly.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from temper.schemas.artifact import LocalArtifactRef
from temper.schemas.base import MSONableModel, ManagedIdentityModel
from temper.schemas.metrics import (
    DatasetErrors,
    DatasetMeasurement,
    ErrorStatistics,
    EvaluationTiming,
    ExperimentMetrics,
    MetricResult,
    RegionalForceErrors,
    RegionalFrameErrors,
    RegionErrors,
    TrainingTiming,
)
from temper.schemas.mlff_experiment_result import (
    MLFFEvaluationManifest,
    MLFFEvaluationResult,
    MLFFExperimentManifest,
    MLFFExperimentResult,
)
from temper.schemas.mlff_spec import (
    MLFFFileLayout,
    MLFFImplementation,
    MLFFSpec,
    PretrainedMLFFSpec,
)
from temper.schemas.mlff_train_bundle import MLFFBundleFiles, MLFFTrainBundle
from temper.schemas.planes import FramePlanes
from temper.schemas.train_unit import TrainingUnit, load_training_units

if TYPE_CHECKING:
    from temper.schemas.entropy import EntropyProfile, EntropyProfilePoint
    from temper.schemas.frame_reference import FrameReference
    from temper.schemas.group import GroupedDomain
    from temper.schemas.info import InfoEntry
    from temper.schemas.quests_adapter import QuestsAdapterConfig
    from temper.schemas.split import (
        SplitConfig,
        SplitGroup,
        TrainValSplitTrajectory,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EntropyProfile": ("temper.schemas.entropy", "EntropyProfile"),
    "EntropyProfilePoint": ("temper.schemas.entropy", "EntropyProfilePoint"),
    "FrameReference": ("temper.schemas.frame_reference", "FrameReference"),
    "GroupedDomain": ("temper.schemas.group", "GroupedDomain"),
    "InfoEntry": ("temper.schemas.info", "InfoEntry"),
    "QuestsAdapterConfig": (
        "temper.schemas.quests_adapter",
        "QuestsAdapterConfig",
    ),
    "SplitConfig": ("temper.schemas.split", "SplitConfig"),
    "SplitGroup": ("temper.schemas.split", "SplitGroup"),
    "TrainValSplitTrajectory": (
        "temper.schemas.split",
        "TrainValSplitTrajectory",
    ),
}


def __getattr__(name: str) -> Any:
    """Lazily import split and grouping schemas on first attribute access.

    Parameters
    ----------
    name : str
        Public schema name requested from ``temper.schemas``.

    Returns
    -------
    Any
        Imported schema class.

    Raises
    ------
    AttributeError
        If ``name`` is not a public export of ``temper.schemas``.
    """
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = [
    "DatasetErrors",
    "DatasetMeasurement",
    "EntropyProfile",
    "EntropyProfilePoint",
    "ErrorStatistics",
    "EvaluationTiming",
    "ExperimentMetrics",
    "FramePlanes",
    "FrameReference",
    "GroupedDomain",
    "InfoEntry",
    "LocalArtifactRef",
    "MLFFBundleFiles",
    "MLFFEvaluationManifest",
    "MLFFEvaluationResult",
    "MLFFExperimentManifest",
    "MLFFExperimentResult",
    "MLFFFileLayout",
    "MLFFImplementation",
    "MLFFSpec",
    "MLFFTrainBundle",
    "MSONableModel",
    "ManagedIdentityModel",
    "MetricResult",
    "PretrainedMLFFSpec",
    "QuestsAdapterConfig",
    "RegionErrors",
    "RegionalForceErrors",
    "RegionalFrameErrors",
    "SplitConfig",
    "SplitGroup",
    "TrainValSplitTrajectory",
    "TrainingTiming",
    "TrainingUnit",
    "load_training_units",
]
