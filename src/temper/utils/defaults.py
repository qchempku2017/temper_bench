"""Default configuration values and constants used by TEMPER.

Environment-backed defaults are read once when this module is imported; metric
and planar-detection constants at the end of this module are fixed built-in
defaults.
"""

from __future__ import annotations

import math
import os
from temper.utils.file_paths import validate_submit_relative_path


def _env_float(name: str, default: float) -> float:
    """Read ``name`` as a finite float, falling back to ``default``.

    An unset, empty, or whitespace-only variable falls back to
    ``default``. A non-empty value is parsed with :func:`float` and must be
    finite; an unparseable or non-finite value raises a ``ValueError``
    naming the variable.

    Parameters
    ----------
    name : str
        Name of the environment variable.
    default : float
        Fallback value when the variable is unset or empty.

    Returns
    -------
    float
        The parsed finite value.

    Raises
    ------
    ValueError
        If the variable is set to a non-empty value that cannot be
        parsed as a finite float (including ``NaN`` and infinities).
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must be a float, got {raw!r}."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Environment variable {name!r} must be a finite float, got "
            f"{raw!r}."
        )
    return value


def _env_int(name: str, default: int) -> int:
    """Read ``name`` as an int, falling back to ``default``.

    An unset, empty, or whitespace-only variable falls back to
    ``default``. A non-empty value is parsed with :func:`int`; an
    unparseable value raises a ``ValueError`` naming the variable.

    Parameters
    ----------
    name : str
        Name of the environment variable.
    default : int
        Fallback value when the variable is unset or empty.

    Returns
    -------
    int
        The parsed value.

    Raises
    ------
    ValueError
        If the variable is set to a non-empty value that cannot be
        parsed as an int.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must be an int, got {raw!r}."
        ) from exc


def _env_float_list(name: str, default: list[float]) -> list[float]:
    """Read ``name`` as a comma-separated list of finite floats, falling back to ``default``.

    An unset, empty, or whitespace-only variable falls back to a copy of
    ``default``. A non-empty value is split on commas and each non-empty entry
    is parsed with :func:`float` and verified to be finite.

    Parameters
    ----------
    name : str
        Name of the environment variable.
    default : list[float]
        Fallback list of floats when the variable is unset or empty.

    Returns
    -------
    list[float]
        The parsed list of finite floating-point values.

    Raises
    ------
    ValueError
        If the variable is set to a non-empty value whose comma-separated
        entries are all empty or contain a token that cannot be parsed as a
        finite float (including ``NaN`` and infinities).
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return list(default)
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError(
            f"Environment variable {name!r} must contain at least one float,"
            f" got {raw!r}."
        )
    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must be a comma-separated list of"
            f" floats, got {raw!r}."
        ) from exc
    if any(not math.isfinite(value) for value in values):
        raise ValueError(
            f"Environment variable {name!r} must contain only finite floats,"
            f" got {raw!r}."
        )
    return values


def _env_submit_directory(name: str, default: str) -> str:
    """Read and validate one submit-relative directory setting.

    Parameters
    ----------
    name : str
        Name of the environment variable configuring the submit directory.
    default : str
        Fallback relative POSIX directory path when ``name`` is unset.

    Returns
    -------
    str
        Validated normalized relative POSIX directory path.

    Raises
    ------
    TypeError
        If the resolved value is not a string.
    ValueError
        If the value is empty, absolute, drive-qualified, uses backslashes, or
        contains empty, current-directory, parent-directory, or unnormalized
        path segments.
    """
    value = os.environ.get(name, default)
    try:
        return validate_submit_relative_path(
            value, label=f"Environment variable {name!r}"
        )
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must be a normalized relative "
            f"POSIX directory, got {value!r}."
        ) from exc


##################################
# Default values for data storage.
##################################
# Shared local root: create_bundles writes model/domain/bundles here;
# job submit adds packaged attempts and job history beneath those
# bundles.
DEFAULT_BUNDLE_WRITE_ROOT: str = os.environ.get(
    "DEFAULT_BUNDLE_WRITE_ROOT", "./bundles"
)
DEFAULT_DATA_DIR: str = os.environ.get("DEFAULT_DATA_DIR", "./data")
# Split output root, also the default input directory for
# create_bundles.
DEFAULT_SPLIT_RESULTS_DIR: str = os.environ.get(
    "DEFAULT_SPLIT_RESULTS_DIR", "./split_results"
)
# Default split configuration read by the ``temper_bench split`` CLI.
DEFAULT_SPLIT_CONFIG_FILE: str = os.environ.get(
    "DEFAULT_SPLIT_CONFIG_FILE", "split_config.json"
)
# Default name of the info file under each data directory.
DEFAULT_METADATA_FILE: str = os.environ.get(
    "DEFAULT_METADATA_FILE", "metadata.json"
)
# Default name of the output file to save grouped domains in a domain.
DEFAULT_GROUPED_DOMAIN_FILE: str = os.environ.get(
    "DEFAULT_GROUPED_DOMAIN_FILE", "grouped_domains.json"
)
# Default name of the output file to save split groups in a domain.
DEFAULT_SPLIT_GROUPS_FILE: str = os.environ.get(
    "DEFAULT_SPLIT_GROUPS_FILE", "split_groups.json"
)
# Default name of the output file to save training units in a domain.
DEFAULT_TRAINING_UNITS_FILE: str = os.environ.get(
    "DEFAULT_TRAINING_UNITS_FILE", "training_units.json"
)

# MLFF source artifacts and fixed submit-folder directories on the local
# machine.
DEFAULT_MLFF_PRETRAINED_MODELS_DIR: str = os.environ.get(
    "DEFAULT_MLFF_PRETRAINED_MODELS_DIR", "./pretrained_models"
)

# MLFF bundle directories on the remote runner server.
DEFAULT_MLFF_MODELS_DIR: str = _env_submit_directory(
    "DEFAULT_MLFF_MODELS_DIR", "pretrained_models"
)
DEFAULT_MLFF_TRAINING_INPUTS_DIR: str = _env_submit_directory(
    "DEFAULT_MLFF_TRAINING_INPUTS_DIR", "training_inputs"
)
DEFAULT_MLFF_TRAINING_OUTPUTS_DIR: str = _env_submit_directory(
    "DEFAULT_MLFF_TRAINING_OUTPUTS_DIR", "training_outputs"
)
DEFAULT_MLFF_TESTING_INPUTS_DIR: str = _env_submit_directory(
    "DEFAULT_MLFF_TESTING_INPUTS_DIR", "testing_inputs"
)
DEFAULT_MLFF_TESTING_OUTPUTS_DIR: str = _env_submit_directory(
    "DEFAULT_MLFF_TESTING_OUTPUTS_DIR", "testing_outputs"
)

##################################
# Default values for creating experiments from extxyz data.
##################################
# Default ratio of test set size to total dataset size (train + val +
# test).
DEFAULT_TEST_RATIO: float = _env_float("DEFAULT_TEST_RATIO", 0.2)
# Default ratios of training set size to train + val dataset size.
_DEFAULT_TRAIN_RATIOS: list[float] = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
DEFAULT_TRAIN_RATIOS: list[float] = _env_float_list(
    "DEFAULT_TRAIN_RATIOS", _DEFAULT_TRAIN_RATIOS
)
# Default maximum number of training data points. If maximum training
# set exceeds this,
#  the training set ratios will be scaled down proportionally.
DEFAULT_MAX_N_TRAIN: int = _env_int("DEFAULT_MAX_N_TRAIN", 3000)
# Default number of independent repeated splits per group.
DEFAULT_SPLIT_REPEATS: int = _env_int("DEFAULT_SPLIT_REPEATS", 3)


# Default analyses for an individual source dataset and distances for planar systems.
DEFAULT_METRIC_NAMES: tuple[str, ...] = (
    "energy_errors", "evaluation_time_per_atom", "force_errors", "stress_errors", "training_time_per_atom",
)
DEFAULT_PLANE_CUTOFF_ANGSTROM: float = 3.0
DEFAULT_MINIMUM_VACUUM_ANGSTROM: float = 6.0

__all__ = [
    "DEFAULT_BUNDLE_WRITE_ROOT",
    "DEFAULT_DATA_DIR",
    "DEFAULT_GROUPED_DOMAIN_FILE",
    "DEFAULT_MAX_N_TRAIN",
    "DEFAULT_METADATA_FILE",
    "DEFAULT_METRIC_NAMES",
    "DEFAULT_MINIMUM_VACUUM_ANGSTROM",
    "DEFAULT_MLFF_MODELS_DIR",
    "DEFAULT_MLFF_PRETRAINED_MODELS_DIR",
    "DEFAULT_MLFF_TESTING_INPUTS_DIR",
    "DEFAULT_MLFF_TESTING_OUTPUTS_DIR",
    "DEFAULT_MLFF_TRAINING_INPUTS_DIR",
    "DEFAULT_MLFF_TRAINING_OUTPUTS_DIR",
    "DEFAULT_PLANE_CUTOFF_ANGSTROM",
    "DEFAULT_SPLIT_CONFIG_FILE",
    "DEFAULT_SPLIT_GROUPS_FILE",
    "DEFAULT_SPLIT_REPEATS",
    "DEFAULT_SPLIT_RESULTS_DIR",
    "DEFAULT_TEST_RATIO",
    "DEFAULT_TRAINING_UNITS_FILE",
    "DEFAULT_TRAIN_RATIOS",
]
