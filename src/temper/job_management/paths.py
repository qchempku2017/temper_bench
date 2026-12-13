"""Readable, portable bundle directory names."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import TYPE_CHECKING
from temper.utils.defaults import DEFAULT_BUNDLE_WRITE_ROOT
from temper.utils.file_paths import normalize_long_path

if TYPE_CHECKING:
    from temper.schemas.mlff_train_bundle import MLFFTrainBundle


def normalize_bundle_root(value: str | Path | None = None) -> Path:
    """Resolve an explicit or environment-configured bundle root.

    Parameters
    ----------
    value : str, Path or None, optional
        Explicit root, overriding DEFAULT_BUNDLE_WRITE_ROOT. The
        fallback is ./bundles. Relative paths use the current working
        directory.

    Returns
    -------
    Path
        Absolute path; no directory is created.
    """
    return normalize_long_path(value or DEFAULT_BUNDLE_WRITE_ROOT)


def _component(value: object, limit: int = 32) -> str:
    """Make a safe, readable directory name from a value across platforms.

    Parameters
    ----------
    value : object
        Label or identifier converted to a string and sanitized for
        filesystem portability.
    limit : int, default 32
        Maximum length of the returned directory component, must be at
        least 10 so truncated values can include an 8-character hash
        suffix.

    Returns
    -------
    str
        Sanitized directory component with unsafe characters replaced and
        an 8-character SHA-256 suffix appended when modified or truncated.

    Raises
    ------
    ValueError
        If ``limit`` is less than 10.
    """
    if limit < 10:
        raise ValueError("limit must be at least 10.")
    original = str(value)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", original).strip(". ") or "unnamed"
    if safe.upper().split(".")[0] in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }:
        safe = "_" + safe
    if safe != original or len(safe) > limit:
        safe = (
            safe[: limit - 9]
            + "_"
            + hashlib.sha256(original.encode()).hexdigest()[:8]
        )
    return safe


def bundle_directory(root: Path, bundle: MLFFTrainBundle) -> Path:
    """Build a readable directory containing the full scientific
    identity.

    Parameters
    ----------
    root : Path
        Configured local store root.
    bundle : MLFFTrainBundle
        Bundle with verified identities.

    Returns
    -------
    Path
        Model/version, domain and bundle directory. The full UUID avoids
        collisions between abbreviated identities. No directory is
        created.

    Notes
    -----
    Do not change the ``bundle__...__<mlff_train_bundle_id>`` directory name
    pattern arbitrarily. Other components (such as bundle lookup in
    ``temper.entrypoints.job``) rely on managed bundle directories starting
    with ``bundle__`` and ending with ``__<mlff_train_bundle_id>`` to infer
    and filter bundle IDs cheaply from paths without loading every
    ``bundle.json`` file in the store.
    """
    unit = bundle.training_unit
    model = bundle.mlff_spec.pretrained_model
    label = "__".join(
        _component(x, 20)
        for x in (unit.grouping_strategy, unit.group_name, unit.method)
    )
    bundle_name = f"bundle__{label}__{unit.unit_type}__n{unit.train_n_frames}"
    bundle_name += f"__repeat{unit.repeat_id}__{bundle.mlff_train_bundle_id}"
    return (
        root
        / f"{_component(model.name)}__{_component(model.version)}"
        / _component(unit.domain)
        / bundle_name
    )


def next_attempt(directory: Path) -> Path:
    """Choose the next unused attempt name while the caller holds the
    store lock.

    Parameters
    ----------
    directory : Path
        Directory belonging to one full bundle identity.

    Returns
    -------
    Path
        Uncreated attempt_NNN path. Existing attempts are never
        overwritten.
    """
    numbers = [
        int(p.name[8:])
        for p in directory.glob("attempt_*")
        if p.name[8:].isascii() and p.name[8:].isdigit()
    ]
    return directory / f"attempt_{max(numbers, default=0) + 1:03d}"
