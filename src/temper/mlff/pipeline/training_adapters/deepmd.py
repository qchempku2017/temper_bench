"""Runtime adapters for DPA-4 and DPA-4C through DeepMD-kit."""

from __future__ import annotations

import json
import os
import subprocess
import shutil
from copy import deepcopy
from pathlib import PurePosixPath
from typing import Any, ClassVar

from temper.mlff.pipeline.training_adapters.base import (
    BaseMLFFAdapter,
    command,
)
from temper.utils.file_writing import write_json_atomically


class _DeepMDAdapter(BaseMLFFAdapter):
    """Shared runtime adapter for DeepMD-kit PyTorch DPA families.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded bundle with a populated ``files`` mapping.
    root : Path
        Absolute directory containing ``bundle.json`` and copied inputs.

    Attributes
    ----------
    backend_flag : str
        DeepMD CLI backend selector (``"--pt"`` or ``"--pt-expt"``).
    model_type : str
        Expected ``model.type`` value in the DeepMD JSON configuration.
    freeze_options : tuple[str, ...]
        Additional flags appended to ``dp ... freeze`` during
        ``prepare_evaluation``.
    extra_retained_output_keys : tuple[str, ...]
        DeepMD-specific retained training outputs (``"adapted_config"``
        and ``"learning_curve"``).
    """

    backend_flag: ClassVar[str]
    model_type: ClassVar[str] = "standard"
    freeze_options: ClassVar[tuple[str, ...]] = ()
    extra_retained_output_keys: ClassVar[tuple[str, ...]] = (
        "adapted_config",
        "learning_curve",
    )

    def _training_file_contents(self, training_stress: bool) -> dict[str, str]:
        """Preserve the checkpoint's model settings and add bundle data
        paths.

        Parameters
        ----------
        training_stress : bool
            Whether the training dataset includes stress labels. When
            ``False``, virial loss prefactors are set to ``0.0``.

        Returns
        -------
        dict[str, str]
            Mapping from the bundle-relative config path to the
            normalized JSON text.

        Raises
        ------
        ValueError
            If required training parameters are missing or fail DeepMD
            schema normalization.
        """
        if self.spec.training_parameters is None:
            raise ValueError(
                "DeepMD fine-tuning requires training_parameters."
            )
        training = deepcopy(self.spec.training_parameters)
        missing = [
            key
            for key in ("model", "loss", "learning_rate", "training_data")
            if key not in training
        ]
        if missing:
            raise ValueError(
                f"DeepMD training_parameters missing required keys: {missing!r}."
            )
        config: dict[str, Any] = {
            "model": training.pop("model"),
            "loss": training.pop("loss"),
            "learning_rate": training.pop("learning_rate"),
        }
        if "optimizer" in training:
            config["optimizer"] = training.pop("optimizer")
        if not training_stress:
            config["loss"]["start_pref_v"] = 0.0
            config["loss"]["limit_pref_v"] = 0.0
        training["training_data"]["systems"] = [
            self.input_path("converted_train")
        ]
        if self.training_unit.val_set is not None:
            if "validation_data" not in training or not isinstance(
                training["validation_data"], dict
            ):
                raise ValueError(
                    "DeepMD fine-tuning with a validation dataset requires a"
                    " validation_data mapping."
                )
            training["validation_data"]["systems"] = [
                self.input_path("converted_validation")
            ]
        else:
            training.pop("validation_data", None)
        # DeepMD appends .pt to save_ckpt; freeze takes the resulting
        # filename.
        training["save_ckpt"] = str(
            PurePosixPath(self.trained_model_path).with_suffix("")
        )
        # Older packaged bundles predate the explicit
        # checkpoint-directory map.
        training["save_dir"] = self.files.training_output_files.get(
            "checkpoints", "training_outputs/deepmd/checkpoints"
        )
        training["disp_file"] = self.output_path("learning_curve")
        config["training"] = training
        config = self._normalize_config(config)

        return {
            self.input_path("config"): (
                json.dumps(config, indent=2, sort_keys=True) + "\n"
            )
        }

    def prepare_training(self) -> None:
        """Normalize legacy input and convert packaged training
        datasets.

        Raises
        ------
        ValueError
            If optimizer definitions conflict or the explicit model type
            is incompatible with this family. No configuration is
            written then.
        OSError
            If packaged configuration or datasets cannot be read or
            written.
        """
        from temper.mlff.pipeline.data_preparation.deepmd import (
            prepare_dataset,
        )

        path = self.root / self.input_path("config")
        raw = json.loads(path.read_text(encoding="utf-8"))
        config = self._normalize_config(raw)
        if config != raw:
            write_json_atomically(path, config)
        for name in ("train", "validation"):
            if name in self.files.training_input_files:
                prepare_dataset(
                    self.root / self.input_path(name),
                    self.root / self.input_path("converted_" + name),
                )

    def _normalize_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Copy explicit configuration into the supported DeepMD JSON
        schema.

        Parameters
        ----------
        config : dict[str, Any]
            Raw DeepMD configuration mapping to validate and normalize.

        Returns
        -------
        dict[str, Any]
            Independent normalized DeepMD configuration dictionary with
            top-level ``optimizer`` and validated ``model.type``.

        Raises
        ------
        ValueError
            If ``model`` uses a preset, ``model.type`` is incompatible
            with ``self.model_type``, or top-level and
            ``training.optimizer`` definitions conflict.
        """
        config = deepcopy(config)
        model = config.setdefault("model", {})
        if "preset" in model:
            raise ValueError(
                "DeepMD presets are unsupported; supply explicit model"
                " settings."
            )
        accepted = (
            {"dpa4", "DPA4", "SeZM", "sezm"}
            if self.model_type == "dpa4"
            else {"standard"}
        )
        if model.setdefault("type", self.model_type) not in accepted:
            raise ValueError(
                f"{self.spec.mlff_type} requires"
                f" model.type={self.model_type!r}."
            )
        training = config.setdefault("training", {})
        if "optimizer" in training:
            optimizer = training.pop("optimizer")
            if "optimizer" in config and config["optimizer"] != optimizer:
                raise ValueError(
                    "Conflicting DeepMD top-level and training.optimizer"
                    " definitions."
                )
            config["optimizer"] = optimizer
        return config

    def _training_commands(self, training_stress: bool) -> tuple[str, ...]:
        """Train on CUDA and write portable weights to the recorded
        output.

        Parameters
        ----------
        training_stress : bool
            Unused here because stress loss weights are already encoded
            in ``input.json``.

        Returns
        -------
        tuple[str, ...]
            Bash commands setting ``DEVICE=cuda``, creating the output
            directory, and launching ``dp ... train --finetune``.
        """
        del training_stress
        lines = [
            "export DEVICE=cuda",
            command(
                "mkdir",
                "-p",
                str(PurePosixPath(self.trained_model_path).parent),
            ),
            command(
                "dp",
                self.backend_flag,
                "train",
                self.input_path("config"),
                "--finetune",
                self.files.pretrained_model,
                "--use-pretrain-script",
                "--output",
                self.output_path("adapted_config"),
            ),
        ]
        return tuple(lines)

    def train(self) -> None:
        """Train to the native epoch budget and materialize the final
        checkpoint.

        Notes
        -----
        DeepMD publishes its final checkpoint through a symlink. Replace
        that link with an ordinary file so exact-file collection can
        reject all remote symlinks while retaining a self-contained
        final model.

        Raises
        ------
        ValueError
            If the published checkpoint points outside the bundle
            directory.
        OSError
            If the final checkpoint is missing or cannot be copied.
        subprocess.CalledProcessError
            If native training fails before completing its budget.
        """
        super().train()
        model = self.root / self.trained_model_path
        if not model.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("DeepMD checkpoint points outside the bundle.")
        if not model.is_file():
            raise FileNotFoundError(model)
        if model.is_symlink():
            temporary = model.with_name(model.name + ".final")
            try:
                shutil.copyfile(model, temporary)
                os.replace(temporary, model)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise

    def prepare_evaluation(self) -> None:
        """Freeze fine-tuned portable weights on the evaluation host
        only.

        Runs ``dp <backend_flag> freeze`` from ``self.root`` for
        fine-tuning bundles, writing the temporary evaluation model to
        ``self.files.evaluation_model`` and appending output to the
        training log. Zero-shot bundles require no freeze step.

        Raises
        ------
        ValueError
            If ``self.files.evaluation_model`` is not configured on a
            fine-tuning bundle.
        subprocess.CalledProcessError
            If the ``dp ... freeze`` command fails.
        OSError
            If the training log cannot be opened or ``dp`` cannot be
            executed.
        """
        if self.bundle.unit_type != "finetune":
            return
        if self.files.evaluation_model is None:
            raise ValueError(
                "DeepMD fine-tuning bundle is missing evaluation_model path."
            )
        output_without_suffix = str(
            PurePosixPath(self.files.evaluation_model).with_suffix("")
        )
        freeze = [
            "dp",
            self.backend_flag,
            "freeze",
            "-c",
            self.trained_model_path,
            "-o",
            output_without_suffix,
            *self.freeze_options,
        ]
        with (self.root / self.output_path("training_log")).open(
            "a", encoding="utf-8"
        ) as log:
            subprocess.run(
                freeze,
                cwd=self.root,
                env={**os.environ, "DEVICE": "cuda"},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


@BaseMLFFAdapter.register(name="dpa4")
class DPA4Adapter(_DeepMDAdapter):
    """Prepare DPA-4 train-and-test bundles.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded DPA-4 bundle with a populated ``files`` mapping.
    root : Path
        Absolute directory containing ``bundle.json`` and copied inputs.

    Attributes
    ----------
    backend_flag : str
        DeepMD PyTorch backend flag (``"--pt"``).
    model_type : str
        Expected DeepMD model type (``"dpa4"``).
    """

    backend_flag = "--pt"
    model_type = "dpa4"


@BaseMLFFAdapter.register(name="dpa4c")
class DPA4CAdapter(_DeepMDAdapter):
    """Prepare DPA-4C train-and-test bundles.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded DPA-4C bundle with a populated ``files`` mapping.
    root : Path
        Absolute directory containing ``bundle.json`` and copied inputs.

    Attributes
    ----------
    backend_flag : str
        DeepMD experimental PyTorch backend flag (``"--pt-expt"``).
    freeze_options : tuple[str, ...]
        Additional freeze arguments (``("--lower-kind", "graph")``).
    """

    backend_flag = "--pt-expt"
    freeze_options = ("--lower-kind", "graph")
