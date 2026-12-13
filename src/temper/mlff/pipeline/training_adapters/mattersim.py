"""MatterSim runtime adapter."""

from __future__ import annotations

import logging
from typing import Any

from temper.mlff.pipeline.training_adapters.base import (
    BaseMLFFAdapter,
    command,
)
from temper.mlff.training_settings import MATTERSIM_MANAGED_ARGUMENTS

logger = logging.getLogger(__name__)

_BOOLEAN_OPTIONS = {
    "include_forces",
    "include_stresses",
    "re_normalize",
    "trainable_scale",
    "trainable_shift",
}


@BaseMLFFAdapter.register(name="mattersim")
class MatterSimAdapter(BaseMLFFAdapter):
    """Prepare MatterSim 1.2.5 train-and-test bundles.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded MatterSim bundle with a populated ``files`` mapping.
    root : Path
        Absolute directory containing ``bundle.json`` and copied inputs.
    """

    def prepare_training(self) -> None:
        """Log deployment verification guidance before MatterSim training.

        MatterSim requires no separate dataset conversion step; this hook
        records the runtime reminder that device/batching patch status
        cannot be inferred from the installed version string alone.
        """
        logger.info(
            "MatterSim device/batching fix status cannot be inferred from"
            " its version. Use the audited dependency build and two-frame"
            " GPU validation in docs/deployment/README.md."
        )

    def _training_file_contents(self, training_stress: bool) -> dict[str, str]:
        """Return no config files: MatterSim accepts all controls on its
        CLI.

        Parameters
        ----------
        training_stress : bool
            Whether the training dataset includes stress labels.

        Returns
        -------
        dict[str, str]
            Empty dictionary because MatterSim uses CLI flags rather
            than a config file.
        """
        return {}

    @staticmethod
    def _options(parameters: dict[str, Any]) -> list[str]:
        """Return native CLI arguments, preserving false boolean
        switches.

        Parameters
        ----------
        parameters : dict[str, Any]
            Training parameters mapping to convert into MatterSim CLI
            flags.

        Returns
        -------
        list[str]
            Ordered CLI arguments where boolean keys in
            ``_BOOLEAN_OPTIONS`` emit ``--<key>`` or ``--no-<key>`` and
            non-``None`` scalar values emit ``("--<key>", str(value))``.
        """
        result: list[str] = []
        for key, value in parameters.items():
            option = f"--{key}"
            if key in _BOOLEAN_OPTIONS:
                result.append(option if value else f"--no-{key}")
            elif value is not None:
                result.extend((option, str(value)))
        return result

    def _training_commands(self, training_stress: bool) -> tuple[str, ...]:
        """Return the CUDA launcher command with bundle options and data
        paths.

        Parameters
        ----------
        training_stress : bool
            Whether the training dataset includes stress labels. When
            ``False``, ``--no-include_stresses`` and
            ``--stress_loss_ratio 0.0`` are passed.

        Returns
        -------
        tuple[str, ...]
            Bash commands creating the working directory, launching
            ``temper.mlff.pipeline.mattersim_final`` via
            ``torch.distributed.run``, and copying ``last_model.pth`` to
            ``self.trained_model_path``.

        Raises
        ------
        ValueError
            If ``training_parameters`` contains any TEMPER-managed CLI
            key (such as ``device``, ``train_data_path``, or
            ``save_path``).
        """
        parameters = dict(self.spec.training_parameters or {})
        reserved = sorted(MATTERSIM_MANAGED_ARGUMENTS.intersection(parameters))
        if reserved:
            raise ValueError(
                "MatterSim training_parameters cannot set TEMPER-managed"
                f" CLI keys: {reserved!r}."
            )
        parameters["early_stop_patience"] = int(parameters["epochs"]) + 1
        parameters["include_forces"] = True
        parameters["include_stresses"] = training_stress
        if not training_stress:
            parameters["stress_loss_ratio"] = 0.0
        work = self.output_path("native_outputs")
        arguments = [
            "$PYTHON_BIN",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            "--module",
            "temper.mlff.pipeline.mattersim_final",
            "--train_data_path",
            self.input_path("train"),
            "--load_model_path",
            self.files.pretrained_model,
            "--save_path",
            work,
            "--save_checkpoint",
            "--device",
            "cuda",
            *self._options(parameters),
        ]
        if self.training_unit.val_set is not None:
            arguments.extend(
                (
                    "--valid_data_path",
                    self.input_path("validation"),
                )
            )
        return (
            command("mkdir", "-p", work),
            command(*arguments),
            command("cp", f"{work}/last_model.pth", self.trained_model_path),
        )

    def train(self) -> None:
        """Train without weight averaging and verify the final epoch was
        reached.

        Notes
        -----
        The launcher runs the native CLI with EMA decay zero. The
        last_model checkpoint therefore contains final-step weights.
        Native epoch indices start at zero; validation-best checkpoints
        are never used for evaluation.

        Raises
        ------
        RuntimeError
            If the exported checkpoint does not record the configured
            last epoch.
        OSError
            If the exported checkpoint cannot be read.
        subprocess.CalledProcessError
            If native training fails.
        """
        import torch

        super().train()
        checkpoint = torch.load(
            self.root / self.trained_model_path,
            map_location="cpu",
            weights_only=False,
        )
        epochs = int((self.spec.training_parameters or {})["epochs"])
        if checkpoint.get("last_epoch") != epochs - 1:
            raise RuntimeError(
                "MatterSim did not complete the configured final epoch."
            )
