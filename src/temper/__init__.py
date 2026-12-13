"""Core package for the TEMPER machine-learning force-field benchmark.

TEMPER provides tools for dataset grouping, reproducible train/validation/test
splitting, MLFF experiment bundle preparation and execution, remote and local
job management, verified result loading, and scientific metric analysis.
"""

from __future__ import annotations

import logging

from temper._version import __version__

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["__version__"]
