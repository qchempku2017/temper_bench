"""Load predictions and original split-data labels for local analysis.

The public manifest_io module loads bundle metadata and checks it against manifests.
The result_loading module composes MLFFExperimentResult objects when requested.
Users must retain their original
split datasets unchanged; this package does not archive or copy them.
"""

from temper.results_loading import manifest_io, result_loading
from temper.results_loading.attempts import (
    load_latest_successful_attempt,
    load_latest_successful_result,
)

__all__ = [
    "load_latest_successful_attempt",
    "load_latest_successful_result",
    "manifest_io",
    "result_loading",
]
