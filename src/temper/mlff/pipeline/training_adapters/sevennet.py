"""SevenNet runtime adapter."""

from __future__ import annotations
from math import gcd
from typing import ClassVar

from temper.mlff.pipeline.training_adapters.base import (
    BaseMLFFAdapter,
    command,
)
from temper.utils.file_writing import dict_to_yaml_text


@BaseMLFFAdapter.register(name="sevennet")
class SevenNetAdapter(BaseMLFFAdapter):
    """Prepare SevenNet 0.13.0 train-and-test bundles.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded SevenNet bundle with a populated ``files`` mapping.
    root : Path
        Absolute directory containing ``bundle.json`` and copied inputs.

    Attributes
    ----------
    extra_retained_output_keys : tuple[str, ...]
        SevenNet-specific retained training output (``"resolved_config"``).
    """

    extra_retained_output_keys: ClassVar[tuple[str, ...]] = (
        "resolved_config",
    )

    def _training_file_contents(self, training_stress: bool) -> dict[str, str]:
        """Return YAML that fine-tunes SevenNet-0 via train.continue.

        The checkpoint supplies pretrained weights and species
        statistics; optimizer, scheduler and epoch counters restart for
        this dataset. The runner reads architecture from the checkpoint
        before training.

        Parameters
        ----------
        training_stress : bool
            Whether the training dataset includes stress labels. When
            ``False``, ``is_train_stress`` is ``False``,
            ``stress_loss_weight`` is set to ``0.0``, and stress metrics
            are omitted from ``error_record``.

        Returns
        -------
        dict[str, str]
            Mapping from the bundle-relative SevenNet YAML config path
            to its serialized text.

        Raises
        ------
        ValueError
            If ``per_epoch`` or ``epoch`` is not a positive integer.
        """
        parameters = dict(self.spec.training_parameters or {})
        model = {
            "train_shift_scale": parameters.pop("train_shift_scale"),
            "train_denominator": parameters.pop("train_denominator"),
        }
        batch_size = parameters.pop("batch_size")
        data_divide_ratio = parameters.pop("data_divide_ratio")

        train = parameters
        raw_per_epoch = train.get("per_epoch", 10)
        if (
            isinstance(raw_per_epoch, bool)
            or not isinstance(raw_per_epoch, int)
            or raw_per_epoch < 1
        ):
            raise ValueError(
                f"SevenNet per_epoch must be a positive integer, got {raw_per_epoch!r}."
            )
        raw_epoch = train.get("epoch")
        if (
            isinstance(raw_epoch, bool)
            or not isinstance(raw_epoch, int)
            or raw_epoch < 1
        ):
            raise ValueError(
                f"SevenNet epoch must be a positive integer, got {raw_epoch!r}."
            )
        # Native SevenNet saves only at multiples of per_epoch. Include
        # the final epoch even when the requested budget is not a
        # multiple of ten.
        train["per_epoch"] = gcd(raw_per_epoch, raw_epoch)
        train["device"] = "cuda"
        train["is_train_stress"] = training_stress
        if not training_stress:
            train["stress_loss_weight"] = 0.0
        train["error_record"] = [
            ["Energy", "RMSE"],
            ["Force", "RMSE"],
        ]
        if training_stress:
            train["error_record"].append(["Stress", "RMSE"])
        train["error_record"].append(["TotalLoss", "None"])
        train["continue"] = {
            "reset_optimizer": True,
            "reset_scheduler": True,
            "reset_epoch": True,
            "checkpoint": self.files.pretrained_model,
        }
        data = {
            "batch_size": batch_size,
            "data_divide_ratio": data_divide_ratio,
            "data_format_args": {"index": ":"},
            "load_trainset_path": [self.input_path("train")],
        }
        if self.training_unit.val_set is not None:
            data["load_validset_path"] = [self.input_path("validation")]
        return {
            self.input_path("config"): dict_to_yaml_text(
                {"model": model, "train": train, "data": data}
            )
        }

    def prepare_training(self) -> None:
        """Resolve the checkpoint architecture before native SevenNet
        training.

        Reads the submitted YAML config and pretrained checkpoint under
        ``self.root``, merges the checkpoint's ``model`` architecture
        settings with the bundle's ``model`` overrides, and writes the
        resolved YAML to ``self.output_path("resolved_config")``.

        Raises
        ------
        KeyError
            If required configuration or checkpoint sections are
            missing.
        OSError
            If the configuration or checkpoint cannot be read, or the
            resolved YAML cannot be written.
        ImportError
            If ``sevenn`` is not installed in the current runtime.
        """
        from temper.mlff.pipeline.data_preparation.sevennet import (
            prepare_config,
        )

        prepare_config(
            self.root / self.input_path("config"),
            self.root / self.output_path("resolved_config"),
            bundle_root=self.root,
        )

    def _training_commands(self, training_stress: bool) -> tuple[str, ...]:
        """Return the native continuation command and final checkpoint
        copy.

        Parameters
        ----------
        training_stress : bool
            Unused here because stress settings are encoded in the YAML
            config.

        Returns
        -------
        tuple[str, ...]
            Bash commands creating the working directory, running
            ``sevenn train`` on the resolved config, and copying
            ``checkpoint_<epoch>.pth`` to ``self.trained_model_path``.
        """
        del training_stress
        epoch = (self.spec.training_parameters or {})["epoch"]
        work = self.output_path("native_outputs")
        return (
            command("mkdir", "-p", work),
            command(
                "sevenn",
                "train",
                self.output_path("resolved_config"),
                "-s",
                "-w",
                work,
            ),
            command(
                "cp",
                f"{work}/checkpoint_{epoch}.pth",
                self.trained_model_path,
            ),
        )
