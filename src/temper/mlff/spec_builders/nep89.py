"""NEP-89 TorchNEP fine-tuning defaults."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, ClassVar
from temper.mlff.spec_builders.base import BaseSpecBuilder
from temper.schemas.mlff_spec import MLFFFileLayout, MLFFImplementation

_TRAINING_DEFAULTS: dict[str, Any] = {
    "run_seed": 42,
    "epoch": 100,
    "batch": 32,
    "lr": 0.01,
    "stop_lr": 1e-6,
    "lambda_e": 0.01,
    "lambda_f": 1.0,
    "lambda_v": 0.01,
    "max_grad_norm": 10.0,
    "lr_scheduler": "plateau",
    "scheduler_patience": 15,
    "early_stop": 0,
    "scheduler_factor": 0.7,
    "stage2": 0,
    "stage2_lr": 1e-3,
    "stage2_lambda_e": 1.0,
    "stage2_lambda_f": 0.05,
    "stage2_lambda_v": 0.1,
    "weight_decay": 1e-4,
}
_OPTIONAL_TRAINING_KEYS: set[str] = {
    "start_stage2",
    "stage2_scheduler_patience",
    "stage2_scheduler_factor",
}
_ARCHITECTURE_KEYS: set[str] = {
    "type",
    "version",
    "zbl",
    "use_typewise_cutoff_zbl",
    "cutoff",
    "n_max",
    "basis_size",
    "l_max",
    "neuron",
}
_LEGACY_TRAINING_KEYS: set[str] = {
    "generation",
    "population",
    "save_potential",
    "lambda_1",
    "lambda_2",
    "pos_noise",
}


@BaseSpecBuilder.register(name="nep89")
class NEP89SpecBuilder(BaseSpecBuilder):
    """Build NEP-89 specifications with architecture owned by the
    pretrained file.

    Parameters
    ----------
    **kwargs : Any
        Builder initialization arguments forwarded to
        :class:`~temper.mlff.spec_builders.base.BaseSpecBuilder`.

    Attributes
    ----------
    default_file_layout : MLFFFileLayout
        Default NEP-89 packaging filenames for ``nep.in``, pretrained
        ``nep89.txt``, and TorchNEP training outputs.
    mlff_type : str
        Registered family key (``"nep89"``).
    implementations : tuple[MLFFImplementation, ...]
        Evaluation software requirements (``gpumd`` and ``calorine``).
    training_implementations : tuple[MLFFImplementation, ...]
        Fine-tuning software requirement (``torchnep``).
    training_defaults : dict[str, Any]
        Default TorchNEP fine-tuning parameters merged with caller
        overrides.
    epoch_key : str
        Native epoch parameter name (``"epoch"``).
    """

    default_file_layout: ClassVar[MLFFFileLayout] = MLFFFileLayout(
        training_input_filenames={
            "config": "nep.in",
        },
        pretrained_model_filename="nep89.txt",
        training_output_filenames={
            "trained_model": "finetuned_nep89.txt",
            "training_log": "training.log",
            "native_outputs": "torchnep",
        },
    )

    mlff_type = "nep89"
    implementations = (
        MLFFImplementation(name="gpumd", version="5.7", kind="executable"),
        MLFFImplementation(name="calorine", version="4.1"),
    )
    training_implementations = (
        MLFFImplementation(name="torchnep", version="1.0.2"),
    )
    training_defaults = _TRAINING_DEFAULTS
    epoch_key = "epoch"

    def prepare_training(self) -> dict[str, Any]:
        """Return native controls, rejecting incompatible architecture
        overrides.

        Returns
        -------
        dict[str, Any]
            Independent copy of TorchNEP fine-tuning parameters with
            caller overrides merged.

        Raises
        ------
        ValueError
            If overrides specify architecture fields derived from the
            pretrained ``nep.txt``, legacy GPUMD/SNES keys, unknown
            parameters, a non-zero or non-integer ``early_stop``, an
            invalid ``epoch`` count, invalid optional stage-2 keys, or a
            ``stage2`` value outside ``(0, 1, False, True)``.
        """
        if self.training_parameters is None:
            return deepcopy(self.training_defaults)
        keys = self.training_parameters.keys()
        architecture = sorted(_ARCHITECTURE_KEYS & keys)
        if architecture:
            raise ValueError(
                "TorchNEP architecture is derived from the pretrained "
                f"nep.txt; remove overrides {architecture!r}."
            )
        legacy = sorted(_LEGACY_TRAINING_KEYS & keys)
        if legacy:
            raise ValueError(
                "GPUMD/SNES training parameters are not supported by "
                f"TorchNEP: {legacy!r}."
            )
        unknown = sorted(
            set(keys) - set(_TRAINING_DEFAULTS) - _OPTIONAL_TRAINING_KEYS
        )
        if unknown:
            raise ValueError(
                f"Unsupported TorchNEP training parameters: {unknown!r}."
            )
        early_stop = self.training_parameters.get("early_stop", 0)
        if type(early_stop) is not int or early_stop != 0:
            raise ValueError(
                "TorchNEP 'early_stop' must be 0 so every configured "
                "epoch is completed."
            )
        training = super().prepare_training()
        stage2 = training["stage2"]
        if not isinstance(stage2, int) or stage2 not in (0, 1):
            raise ValueError("TorchNEP 'stage2' must be 0 or 1.")
        for key in ("start_stage2", "stage2_scheduler_patience"):
            if key in training and (
                isinstance(training[key], bool)
                or not isinstance(training[key], int)
            ):
                raise ValueError(f"TorchNEP {key!r} must be an integer.")
        if "stage2_scheduler_factor" in training and (
            isinstance(training["stage2_scheduler_factor"], bool)
            or not isinstance(
                training["stage2_scheduler_factor"], (int, float)
            )
        ):
            raise ValueError(
                "TorchNEP 'stage2_scheduler_factor' must be a number."
            )
        return training
