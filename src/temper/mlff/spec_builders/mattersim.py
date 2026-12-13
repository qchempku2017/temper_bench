"""MatterSim fine-tuning defaults."""

from __future__ import annotations

from typing import ClassVar

from temper.mlff.spec_builders.base import BaseSpecBuilder
from temper.mlff.training_settings import MATTERSIM_MANAGED_ARGUMENTS
from temper.schemas.mlff_spec import MLFFFileLayout, MLFFImplementation


@BaseSpecBuilder.register(name="mattersim")
class MatterSimSpecBuilder(BaseSpecBuilder):
    """Build a MatterSim specification from a local checkpoint file.

    Batch size defaults to one while upstream issue #163 remains
    unresolved in the pinned 1.2.5 release; callers can override it for
    patched builds.

    Parameters
    ----------
    **kwargs : Any
        Builder initialization arguments forwarded to
        :class:`~temper.mlff.spec_builders.base.BaseSpecBuilder`.

    Attributes
    ----------
    default_file_layout : MLFFFileLayout
        Default MatterSim packaging filenames for training scripts,
        pretrained weights, and training outputs.
    mlff_type : str
        Registered family key (``"mattersim"``).
    implementations : tuple[MLFFImplementation, ...]
        Pinned ``mattersim`` runtime dependency.
    epoch_key : str
        Native epoch parameter name (``"epochs"``).
    patience_key : str
        TEMPER-managed early-stopping field (``"early_stop_patience"``).
    reserved_training_keys : frozenset[str]
        TEMPER-managed MatterSim CLI options that callers cannot override.
    training_defaults : dict[str, Any]
        Default MatterSim fine-tuning parameters merged with caller
        overrides.
    """

    default_file_layout: ClassVar[MLFFFileLayout] = MLFFFileLayout(
        training_input_filenames={
            "script": "run.sh",
        },
        pretrained_model_filename="mattersim.pth",
        training_output_filenames={
            "trained_model": "finetuned_mattersim.pth",
            "training_log": "training.log",
            "native_outputs": "mattersim",
        },
    )

    mlff_type = "mattersim"
    implementations = (MLFFImplementation(name="mattersim", version="1.2.5"),)
    epoch_key = "epochs"
    patience_key = "early_stop_patience"
    reserved_training_keys: ClassVar[frozenset[str]] = MATTERSIM_MANAGED_ARGUMENTS
    training_defaults = {
        "run_name": "temper",
        "epochs": 200,
        "batch_size": 1,
        "lr": 2e-4,
        "step_size": 10,
        "force_loss_ratio": 1.0,
        "stress_loss_ratio": 0.1,
        "seed": 42,
        "re_normalize": False,
        "scale_key": "per_species_forces_rms",
        "shift_key": "per_species_energy_mean_linear_reg",
        "init_scale": None,
        "init_shift": None,
        "trainable_scale": False,
        "trainable_shift": False,
        "ckpt_interval": 10,
        "cutoff": 5.0,
        "threebody_cutoff": 4.0,
    }
