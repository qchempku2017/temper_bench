"""MACE naive fine-tuning defaults."""

from __future__ import annotations

from typing import Any, ClassVar
from temper.mlff.spec_builders.base import BaseSpecBuilder
from temper.mlff.training_settings import MACE_FINAL_EPOCH_SETTINGS
from temper.schemas.mlff_spec import MLFFFileLayout, MLFFImplementation


@BaseSpecBuilder.register(name="mace")
class MACESpecBuilder(BaseSpecBuilder):
    """Build a MACE specification; see BaseSpecBuilder for source and
    override options.

    Parameters
    ----------
    **kwargs : Any
        Builder initialization arguments forwarded to
        :class:`~temper.mlff.spec_builders.base.BaseSpecBuilder`.

    Attributes
    ----------
    default_file_layout : MLFFFileLayout
        Default MACE packaging filenames for native configs, scripts,
        pretrained weights, and training outputs.
    mlff_type : str
        Registered family key (``"mace"``).
    implementations : tuple[MLFFImplementation, ...]
        Pinned ``mace-torch`` runtime dependency.
    epoch_key : str
        Native epoch parameter name (``"max_num_epochs"``).
    patience_key : str
        TEMPER-managed early-stopping field (``"patience"``).
    training_defaults : dict[str, Any]
        Default MACE fine-tuning parameters merged with caller
        overrides.
    """

    default_file_layout: ClassVar[MLFFFileLayout] = MLFFFileLayout(
        training_input_filenames={
            "script": "run.sh",
            "config": "mace.yaml",
        },
        pretrained_model_filename="mace.model",
        training_output_filenames={
            "trained_model": "finetuned_mace.model",
            "training_log": "training.log",
            "native_models": "mace/models",
            "checkpoints": "mace/checkpoints",
            "logs": "mace/logs",
            "metrics": "mace/results",
        },
    )

    mlff_type = "mace"
    implementations = (
        MLFFImplementation(name="mace-torch", version="0.3.16"),
    )
    epoch_key = "max_num_epochs"
    patience_key = "patience"
    training_defaults = {
        "energy_key": "energy",
        "forces_key": "forces",
        "stress_key": "stress",
        "multiheads_finetuning": False,
        "energy_weight": 10.0,
        "forces_weight": 10.0,
        "stress_weight": 1.0,
        "loss": "stress",
        "E0s": "estimated",
        "lr": 0.001,
        "weight_decay": 0.0,
        "scaling": "rms_forces_scaling",
        "batch_size": 4,
        "max_num_epochs": 100,
        **MACE_FINAL_EPOCH_SETTINGS,
        "ema_decay": 0.999,
        "amsgrad": True,
        "clip_grad": 1.0,
        "default_dtype": "float32",
        "seed": 42,
    }

    def prepare_training(self) -> dict[str, Any]:
        """Build parameters that export the configured final epoch
        weights.

        Returns
        -------
        dict[str, Any]
            Native parameters with averaging disabled and every epoch
            saved.

        Raises
        ------
        ValueError
            If overrides enable averaging, checkpoint restart, sparse
            checkpoint evaluation, or best-only checkpoint storage, or
            epochs are invalid.
        """
        parameters = super().prepare_training()
        for key, expected in MACE_FINAL_EPOCH_SETTINGS.items():
            actual = parameters.get(key)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(
                    f"{key} must be {expected!r} for final-epoch evaluation."
                )
        return parameters
