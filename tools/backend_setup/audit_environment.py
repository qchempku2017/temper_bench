"""Record installed versions and source modifications without importing
models.

Run with the execution environment's interpreter, passing an output JSON
path. This is an installation audit and can run on a login node; it
performs no GPU operations. RECORD hashes describe wheel installation
state, not a trusted signature. Compare reported changes with the
preserved compatibility patches.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import re
import shutil
import sys


def _normalize_name(name: str) -> str:
    """Normalize a Python distribution name according to PEP 503.

    Parameters
    ----------
    name : str
        Raw distribution name from package metadata.

    Returns
    -------
    str
        Lowercase distribution name with runs of ``-``, ``_``, and ``.``
        collapsed to a single ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def main(output: Path | None = None) -> None:
    """Write package versions and modified backend Python source hashes.

    Parameters
    ----------
    output : Path or None, optional
        Output JSON path. When ``None``, parses the positional ``output``
        path from command-line arguments via ``argparse``, resolved
        against the current working directory. Missing ``RECORD``
        metadata or missing hashes are reported as unverified, and
        missing Python files referenced in ``RECORD`` are reported
        separately; neither is interpreted as evidence of an unmodified
        build.

    Raises
    ------
    OSError
        If readable installed source files or the output path cannot be
        accessed.
    """
    selected = {
        "mace-torch",
        "mattersim",
        "calorine",
        "torchnep",
        "sevenn",
        "deepmd-kit",
        "temper-bench",
    }
    records: dict[str, object] = {"python": sys.version, "prefix": sys.prefix}
    versions: dict[str, str] = {}
    seen_normalized: set[str] = set()
    changes: dict[str, str] = {}
    unverified: list[str] = []
    missing: list[str] = []
    for package in distributions():
        name = package.metadata["Name"]
        normalized = _normalize_name(name)
        if normalized in seen_normalized:
            continue  # First distribution wins in an environment overlay.
        seen_normalized.add(normalized)
        versions[name] = package.version
        if normalized not in selected:
            continue
        if package.files is None:
            unverified.append(f"{name}:RECORD")
            continue
        for entry in package.files:
            if entry.suffix != ".py":
                continue
            path = Path(package.locate_file(entry))
            key = name + ":" + str(entry)
            if not entry.hash or entry.hash.mode != "sha256":
                unverified.append(key)
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).digest()
            except FileNotFoundError:
                missing.append(key)
                continue
            if (
                base64.urlsafe_b64encode(digest).decode().rstrip("=")
                != entry.hash.value
            ):
                changes[key] = digest.hex()
    records.update(
        packages=versions,
        modified_python_files=changes,
        unverified_python_files=unverified,
        missing_python_files=missing,
    )
    gpumd = shutil.which("gpumd")
    if gpumd:
        with Path(gpumd).open("rb") as stream:
            gpumd_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        records["gpumd"] = {
            "path": gpumd,
            "sha256": gpumd_hash,
        }
    if output is None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "output",
            type=Path,
            help="Path to the output JSON file for the environment audit.",
        )
        target = parser.parse_args().output
    else:
        target = output
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
