"""Write portable MLFF bundles for installed TEMPER runtimes."""

from pathlib import Path

from temper.mlff.bundle_writers.base import MLFFBundleWriter
from temper.schemas.mlff_train_bundle import MLFFTrainBundle


def write_submit_folder(
    bundle: MLFFTrainBundle,
    target_dir: str | Path | None = None,
    *,
    bundle_write_root: str | Path | None = None
) -> tuple[Path, MLFFTrainBundle]:
    """Package an experiment for the installed TEMPER runtime.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Bundle and local input references to copy, without modifying the
        object.
    target_dir : str, Path, or None
        Exact new destination directory, relative to the working directory
        when not absolute. ``None`` allocates the next numbered
        ``attempt_NNN`` directory inside the bundle's directory under
        ``bundle_write_root``.
    bundle_write_root : str, Path or None, optional
        Automatic layout root, relative to the current directory.
        Defaults to DEFAULT_BUNDLE_WRITE_ROOT or ./bundles. Cannot
        accompany target_dir.

    Returns
    -------
    tuple[Path, MLFFTrainBundle]
        The first value is the absolute path to the new directory. The
        second is a separate bundle whose files field records the
        planned layout and whose contents match bundle.json. Its training unit
        records the absolute original dataset root for later analysis. The
        original bundle is unchanged.

    Raises
    ------
    FileExistsError
        If ``target_dir`` already exists.
    ValueError
        If both destination options are supplied, inputs or identities
        are invalid, a pretrained artifact has changed, or current
        packaging settings differ from the bundle's existing file
        locations.
    OSError
        If inputs cannot be read or the destination cannot be created or
        written. An existing destination is never overwritten.

    Notes
    -----
    Keep the originals at their recorded locations for analysis. The
    packaged copies are temporary. Run ``bash run.sh`` in the new directory
    with TEMPER and the chosen model software installed.

    See Also
    --------
    MLFFTrainBundle.write_submit_folder : Equivalent method on a bundle.
    """
    return MLFFBundleWriter(bundle).write_submit_folder(
        target_dir, bundle_write_root=bundle_write_root
    )


__all__ = ["MLFFBundleWriter", "write_submit_folder"]
