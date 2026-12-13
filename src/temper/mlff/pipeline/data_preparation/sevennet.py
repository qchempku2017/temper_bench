"""Resolve native SevenNet model settings from the submitted
checkpoint."""

from __future__ import annotations

from pathlib import Path

from ruamel.yaml import YAML

from temper.utils.file_paths import resolve_path_in_bundle
from temper.utils.file_writing import dict_to_yaml_text


def prepare_config(
    config_path: Path, output_path: Path, *, bundle_root: Path
) -> None:
    """Write training YAML with checkpoint architecture and bundle
    controls.

    Parameters
    ----------
    config_path : Path
        Submitted YAML containing training controls and the checkpoint
        path.
    output_path : Path
        Destination consumed by the native sevenn train command.
    bundle_root : Path
        Directory against which the YAML's relative checkpoint path is
        resolved.

    Returns
    -------
    None
        Writes the resolved YAML while preserving its bundle-relative
        paths.

    Raises
    ------
    ValueError
        If ``train.continue.checkpoint`` is not a valid bundle-relative
        path or escapes ``bundle_root``.
    KeyError
        If ``config_path`` is missing ``train.continue.checkpoint`` or
        ``model``, or the loaded checkpoint YAML dict lacks ``model``.
    OSError
        If ``config_path`` or the checkpoint cannot be read, or
        ``output_path`` cannot be written.
    ImportError
        If ``sevenn`` is not installed in the current runtime.
    """
    from sevenn.util import load_checkpoint

    config = YAML(typ="safe").load(config_path.read_text(encoding="utf-8"))
    checkpoint_path = resolve_path_in_bundle(
        bundle_root, config["train"]["continue"]["checkpoint"]
    )
    checkpoint = load_checkpoint(str(checkpoint_path))
    model = checkpoint.yaml_dict(mode="continue")["model"]
    model.update(config["model"])
    config["model"] = model
    output_path.write_text(
        dict_to_yaml_text(config), encoding="utf-8", newline="\n"
    )
