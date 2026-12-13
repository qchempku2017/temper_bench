"""Convert one TEMPER extxyz dataset to DeepMD NumPy systems."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile


def prepare_dataset(source: str | Path, destination: str | Path) -> None:
    """Convert labeled extxyz structures into DeepMD NumPy system
    directories.

    Conversion writes into a sibling staging directory first and swaps
    it into ``destination`` upon success, so reruns replace prior
    converted directories idempotently and failures leave no partial
    output behind.

    Parameters
    ----------
    source : str or Path
        Input extxyz dataset, read through dpdata's ASE structure
        reader.
    destination : str or Path
        Target directory in which to write the converted systems. Any
        existing directory at this path is replaced atomically after
        conversion succeeds.

    Returns
    -------
    None
        Writes files for the native DeepMD training command.

    Raises
    ------
    NotADirectoryError
        If ``destination`` already exists and is not a directory.
    OSError
        If ``source`` cannot be read or ``destination`` cannot be
        created or replaced.
    ImportError
        If ``dpdata`` is not installed in the current runtime.
    """
    from dpdata import MultiSystems

    source = Path(source)
    destination = Path(destination)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"DeepMD dataset destination is not a directory: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
    )
    try:
        # Dpdata does not read extxyz. Must specify ase/structure.
        # File first converted into ase Atoms, then into MultiSystems.
        systems = MultiSystems.from_file(str(source), fmt="ase/structure")
        systems.to("deepmd/npy", str(staging))
        if destination.exists() or destination.is_symlink():
            backup = staging.with_name(f"{staging.name}.bak")
            destination.rename(backup)
            try:
                staging.rename(destination)
            except BaseException:
                backup.rename(destination)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
