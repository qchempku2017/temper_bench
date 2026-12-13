"""Compute benchmark metrics from checked experiment results."""

from __future__ import annotations

from temper.result_analysis import errors, performance
from temper.result_analysis.base import BaseMetric
from temper.result_analysis.compute import (
    compute_metrics,
    iter_bundle_metrics,
    make_metric,
)
from temper.result_analysis.io import read_metrics, write_metrics
from temper.result_analysis.regions import detect_planes

__all__ = [
    "BaseMetric",
    "compute_metrics",
    "detect_planes",
    "errors",
    "iter_bundle_metrics",
    "make_metric",
    "performance",
    "read_metrics",
    "write_metrics",
]
