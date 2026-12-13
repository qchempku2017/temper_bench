"""NEP-89 TorchNEP runtime adapter."""

from __future__ import annotations

from math import isclose
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import shutil

from ase.data import chemical_symbols
from temper.utils.extxyz import iter_extxyz_metadata

from temper.mlff.pipeline.training_adapters.base import BaseMLFFAdapter


def _nep_architecture(path: Path) -> tuple[list[str], set[str]]:
    """Translate a GPUMD NEP4 header into TorchNEP ``nep.in`` lines
    (architecture-relevant sections).

    Parameters
    ----------
    path : Path
        Path to the pretrained GPUMD ``nep.txt`` model file.

    Returns
    -------
    tuple[list[str], set[str]]
        A two-element tuple ``(lines, symbols)`` where ``lines`` are the
        TorchNEP ``nep.in`` architecture lines (``version 4``, ``type``,
        optional ``zbl`` and ``use_typewise_cutoff_zbl``, ``cutoff``,
        ``n_max``, ``basis_size``, ``l_max``, and ``neuron``) and
        ``symbols`` is the set of chemical element symbols covered by
        the pretrained model.

    Raises
    ------
    ValueError
        If the header does not describe a valid ``nep4`` or
        ``nep4_zbl`` model, has mismatched or invalid element symbols,
        has ZBL cutoffs incompatible with TorchNEP, or contains invalid
        cutoff/descriptor/network values.
    OSError
        If ``path`` cannot be read.
    """
    with path.open(encoding="utf-8") as stream:
        rows = [stream.readline().split() for _ in range(7)]

    header = rows[0]
    if len(header) < 3 or header[0] not in {"nep4", "nep4_zbl"}:
        raise ValueError(
            "NEP-89 fine-tuning requires a GPUMD nep4 or nep4_zbl model."
        )
    try:
        type_count = int(header[1])
    except ValueError as error:
        raise ValueError(
            "Invalid element count in pretrained NEP header."
        ) from error
    symbols = header[2:]
    if type_count <= 0 or len(symbols) != type_count:
        raise ValueError(
            "Pretrained NEP header element count does not match its type list."
        )
    if len(set(symbols)) != len(symbols) or any(
        symbol not in chemical_symbols[1:] for symbol in symbols
    ):
        raise ValueError(
            "Pretrained NEP header contains invalid element symbols."
        )

    cursor = 1

    def take(name: str, minimum_values: int) -> list[str]:
        """Consume the next NEP header line and verify its keyword and
        length.

        Parameters
        ----------
        name : str
            Expected case-insensitive keyword at the start of the line.
        minimum_values : int
            Minimum number of whitespace-separated values required after
            ``name``.

        Returns
        -------
        list[str]
            Tokens following the keyword on the consumed header line.

        Raises
        ------
        ValueError
            If the current line is missing, does not start with
            ``name``, or has fewer than ``minimum_values`` tokens.
        """
        nonlocal cursor
        row = rows[cursor] if cursor < len(rows) else []
        cursor += 1
        if len(row) < minimum_values + 1 or row[0].lower() != name.lower():
            raise ValueError(
                f"Pretrained NEP header is missing a valid {name} line."
            )
        return row[1:]

    lines = ["version 4", f"type {type_count} " + " ".join(symbols)]
    if header[0] == "nep4_zbl":
        zbl = take("zbl", 2)
        if len(zbl) not in {2, 3}:
            raise ValueError(
                "Pretrained NEP zbl line has an unsupported shape."
            )
        try:
            inner, outer = map(float, zbl[:2])
            factor = float(zbl[2]) if len(zbl) == 3 else None
        except ValueError as error:
            raise ValueError(
                "Pretrained NEP zbl cutoffs must be numeric."
            ) from error
        if (
            inner <= 0
            or outer <= 0
            or not isclose(inner * 2.0, outer, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError(
                "TorchNEP requires the pretrained ZBL inner cutoff to equal "
                "half the outer cutoff."
            )
        if factor is not None and factor <= 0:
            raise ValueError(
                "Pretrained typewise ZBL factor must be positive."
            )
        lines.append(f"zbl {zbl[1]}")
        if factor is not None:
            lines.append(f"use_typewise_cutoff_zbl {zbl[2]}")

    cutoff = take("cutoff", 2)
    n_max = take("n_max", 2)
    basis_size = take("basis_size", 2)
    l_max = take("l_max", 1)
    ann = take("ANN", 1)
    try:
        if len(cutoff) not in {2, 4}:
            raise ValueError
        if len(n_max) != 2 or len(basis_size) != 2:
            raise ValueError
        if any(float(value) <= 0 for value in cutoff[:2]):
            raise ValueError
        if any(int(value) < 0 for value in n_max[:2] + basis_size[:2]):
            raise ValueError
        if (
            not 1 <= len(l_max) <= 7
            or int(l_max[0]) <= 0
            or any(int(value) < 0 for value in l_max[1:])
        ):
            raise ValueError
        if len(ann) != 2 or int(ann[0]) <= 0 or int(ann[1]) != 0:
            raise ValueError
    except ValueError as error:
        raise ValueError(
            "Pretrained NEP architecture contains invalid values."
        ) from error

    lines.extend(
        (
            "cutoff " + " ".join(cutoff[:2]),
            "n_max " + " ".join(n_max[:2]),
            "basis_size " + " ".join(basis_size[:2]),
            "l_max " + " ".join(l_max),
            f"neuron {ann[0]}",
        )
    )
    return lines, set(symbols)


def _parameter_line(key: str, value: str | int | float | bool) -> str:
    """Render one scalar TorchNEP hyperparameter.

    Parameters
    ----------
    key : str
        TorchNEP ``nep.in`` parameter name.
    value : str, int, float, or bool
        Scalar parameter value. Booleans are converted to ``0`` or
        ``1``.

    Returns
    -------
    str
        Single ``"<key> <value>"`` line for ``nep.in``.
    """
    if isinstance(value, bool):
        value = int(value)
    return f"{key} {value}"


@BaseMLFFAdapter.register(name="nep89")
class NEP89Adapter(BaseMLFFAdapter):
    """Prepare TorchNEP 1.0.2 and calorine 4.1 bundles.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded NEP-89 bundle with a populated ``files`` mapping.
    root : Path
        Absolute directory containing ``bundle.json`` and copied inputs.
    """

    def _check_chemical_symbols(self, model_symbols: set[str]) -> None:
        """Require periodic data whose species are covered by the
        pretrained model.

        Parameters
        ----------
        model_symbols : set[str]
            Chemical element symbols supported by the pretrained NEP
            model header.

        Raises
        ------
        ValueError
            If any frame in the training or validation dataset is not
            fully 3D periodic or contains an element symbol absent from
            ``model_symbols``.
        OSError
            If a packaged training or validation extxyz file cannot be
            read.
        """
        if self.training_unit.train_set is None:
            raise ValueError(
                "NEP-89 fine-tuning requires a training dataset."
            )
        filenames = [self.input_path("train")]
        if self.training_unit.val_set is not None:
            filenames.append(self.input_path("validation"))
        symbols: set[str] = set()
        for filename in filenames:
            source = self.root / filename
            for frame_index, frame in enumerate(
                iter_extxyz_metadata(source, read_symbols=True)
            ):
                if not frame.fully_periodic:
                    raise ValueError(
                        "NEP-89 fine-tuning requires fully periodic"
                        f" structures; frame {frame_index} in {source} is not"
                        " periodic in every direction."
                    )
                symbols.update(frame.symbols)
        missing = sorted(symbols - model_symbols)
        if missing:
            raise ValueError(
                "NEP training data contains elements absent from the"
                f" pretrained model: {missing!r}."
            )

    def _training_file_contents(self, training_stress: bool) -> dict[str, str]:
        """Return nep.in with checkpoint architecture and bundle
        controls.

        The pretrained header determines species and network dimensions.
        Dataset species must be covered, periodicity must be complete,
        and validation data is required for monitoring training losses.

        Parameters
        ----------
        training_stress : bool
            Whether the training dataset includes stress labels. When
            ``False``, ``lambda_v`` and ``stage2_lambda_v`` are set to
            ``0.0``.

        Returns
        -------
        dict[str, str]
            Mapping from the bundle-relative ``nep.in`` path to its text
            contents.

        Raises
        ------
        ValueError
            If the pretrained ``nep.txt`` header is invalid, or dataset
            frames are non-periodic or contain unsupported elements.
        OSError
            If the pretrained model or packaged dataset files cannot be
            read.
        """
        model_path = self.root / self.files.pretrained_model
        architecture, model_symbols = _nep_architecture(model_path)

        self._check_chemical_symbols(model_symbols)

        parameters = dict(self.spec.training_parameters or {})
        parameters["early_stop"] = 0
        # run_seed belongs to train_nep's Python API, not the nep.in
        # grammar.
        parameters.pop("run_seed", None)
        if not training_stress:
            parameters["lambda_v"] = 0.0
            parameters["stage2_lambda_v"] = 0.0
        lines = architecture + [
            _parameter_line(key, value)
            for key, value in parameters.items()
            if value is not None
        ]
        return {self.input_path("config"): "\n".join(lines) + "\n"}

    def _training_commands(self, training_stress: bool) -> tuple[str, ...]:
        """Return no shell commands: TorchNEP is called through its Python
        API.

        Parameters
        ----------
        training_stress : bool
            Whether the training dataset includes stress labels.

        Returns
        -------
        tuple[str, ...]
            Empty tuple because ``NEP89Adapter.train`` invokes
            ``torchnep.train_nep`` directly in Python.
        """
        return ()

    def train(self) -> None:
        """Fine-tune with TorchNEP and retain the configured final epoch
        model.

        All input and output paths resolve against the bundle root.
        Returns None after copying nep_final.txt to the bundle's
        trained-model path. Backend exceptions propagate to stop the
        pipeline before evaluation.

        Raises
        ------
        RuntimeError
            If the loss history is malformed or does not reach the
            configured epoch count.
        OSError
            If the final model or loss history cannot be read or copied.
        """
        from torchnep import train_nep

        output = self.root / self.output_path("native_outputs")
        log_path = self.root / self.output_path("training_log")
        with log_path.open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                train_nep(
                    str(self.root / self.input_path("config")),
                    str(self.root / self.input_path("train")),
                    valid_file=str(self.root / self.input_path("validation")),
                    finetune_from=str(self.root / self.files.pretrained_model),
                    output_dir=str(output),
                    device="cuda",
                    restart=False,
                    recompute_q_scaler=False,
                    slim_types=True,
                    run_seed=(self.spec.training_parameters or {}).get(
                        "run_seed", 42
                    ),
                )
        rows = [
            line.split()
            for line in (output / "loss.out").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not rows:
            raise RuntimeError(
                "NEP did not complete the configured final epoch."
            )
        try:
            last_epoch = int(rows[-1][0])
        except ValueError as error:
            raise RuntimeError(
                "NEP loss.out ended with a non-integer epoch entry."
            ) from error
        if last_epoch != int((self.spec.training_parameters or {})["epoch"]):
            raise RuntimeError(
                "NEP did not complete the configured final epoch."
            )
        shutil.copy2(
            output / "nep_final.txt", self.root / self.trained_model_path
        )
