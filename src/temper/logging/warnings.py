"""Warning categories emitted by TEMPER."""

from __future__ import annotations


class TemperWarning(UserWarning):
    """Base class for actionable, non-fatal TEMPER conditions.

    Emitted when a workflow step succeeds with a condition that may
    affect dataset coverage, execution speed, or result interpretation.
    Callers can filter or escalate all TEMPER warnings with
    ``warnings.filterwarnings(..., category=TemperWarning)``.
    """


class DataQualityWarning(TemperWarning):
    """Warn that input data may be incomplete or unsuitable for some
    uses.

    Emitted during grouping, splitting, or evaluation when dataset
    metadata or labels have non-fatal gaps (such as missing optional
    properties or unpopulated subgroups). Callers can filter these
    specifically via ``category=DataQualityWarning``.
    """


class BackendFallbackWarning(TemperWarning):
    """Warn that a requested automatic backend route used a slower
    fallback.

    Emitted when an optional accelerator or preferred execution backend
    (for example, a GPU-accelerated entropy calculation route) is
    unavailable and TEMPER falls back to an equivalent CPU or reference
    implementation. Filter via ``category=BackendFallbackWarning``.
    """


class PerformanceWarning(TemperWarning):
    """Warn that a configuration may perform poorly or produce sparse
    output.

    Emitted when user-selected parameters (such as small batch sizes,
    large atom counts, or restrictive split thresholds) remain valid but
    may degrade throughput or yield small sample sizes. Filter via
    ``category=PerformanceWarning``.
    """


__all__ = [
    "TemperWarning",
    "DataQualityWarning",
    "BackendFallbackWarning",
    "PerformanceWarning",
]
