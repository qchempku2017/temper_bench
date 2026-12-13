"""Shared backend configuration and commands for the installed
runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
import logging
import shlex
import os
import subprocess
import sys
from typing import Any, ClassVar, TYPE_CHECKING, TypeVar

AdapterT = TypeVar("AdapterT", bound="BaseMLFFAdapter")

if TYPE_CHECKING:
    from temper.schemas.mlff_train_bundle import MLFFBundleFiles, MLFFTrainBundle
    from temper.schemas.mlff_spec import MLFFSpec
    from temper.schemas.train_unit import TrainingUnit


def command(*arguments: Any) -> str:
    """Quote a command while preserving the runtime-owned Python shell
    variable.

    Parameters
    ----------
    *arguments : Any
        Executable and arguments, converted to strings and shell-quoted.
        The exact value ``$PYTHON_BIN`` expands the runtime's Python path.

    Returns
    -------
    str
        One Bash command line. This function does not execute it.
    """
    return " ".join(
        (
            '"$PYTHON_BIN"'
            if argument == "$PYTHON_BIN"
            else shlex.quote(str(argument))
        )
        for argument in arguments
    )


logger = logging.getLogger(__name__)


class BaseMLFFAdapter(ABC):
    """Translate a packaged bundle into one backend's native training
    inputs.

    Parameters
    ----------
    bundle : MLFFTrainBundle
        Loaded bundle with a populated files mapping.
    root : Path
        Absolute directory containing bundle.json and its copied inputs.

    Attributes
    ----------
    bundle : MLFFTrainBundle
        Packaged experiment used for execution.
    root : Path
        Directory against which all paths in files are resolved.
    files : MLFFBundleFiles
        Packaged input paths and output locations. Label availability is recorded
        on the training unit.
    registry : dict[str, type[BaseMLFFAdapter]]
        Adapter classes indexed by family names and optional aliases.
    extra_retained_output_keys : tuple[str, ...]
        Backend-specific entries in ``training_output_files`` appended to
        the shared retained output keys on subclasses.
    retained_output_keys : tuple[str, ...]
        Entries in ``training_output_files`` to download after a remote
        attempt. Composed automatically from the shared base keys and
        ``extra_retained_output_keys``; checkpoint and converted-dataset
        directories are excluded.
    spec : MLFFSpec
        Model specification stored in bundle.
    training_unit : TrainingUnit
        Dataset selection stored in bundle.
    trained_model_path : str
        Bundle-relative fine-tuned model location. Available only for
        fine-tuning bundles; zero-shot evaluation uses files.pretrained_model.

    Raises
    ------
    ValueError
        If bundle.files is None because the bundle has not been packaged.

    Notes
    -----
    Packaging filenames belong to MLFFSpec.file_layout. Adapters use
    the resolved paths in bundle.files and never choose package names.
    """

    registry: ClassVar[dict[str, type[BaseMLFFAdapter]]] = {}
    _common_retained_output_keys: ClassVar[tuple[str, ...]] = (
        "training_predictions",
        "trained_model",
        "training_log",
    )
    extra_retained_output_keys: ClassVar[tuple[str, ...]] = ()
    retained_output_keys: ClassVar[tuple[str, ...]] = (
        _common_retained_output_keys
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Compose class-level ``retained_output_keys`` for subclasses.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to ``super().__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        cls.retained_output_keys = (
            *cls._common_retained_output_keys,
            *cls.extra_retained_output_keys,
        )

    @classmethod
    def register(
        cls, name: str, alias: str | list[str] | None = None
    ) -> Callable[[type[AdapterT]], type[AdapterT]]:
        """Return a decorator that registers a runtime adapter.

        Parameters
        ----------
        name : str
            Primary key accepted by mlff_adapter_factory.
        alias : str, list[str], or None, optional
            Additional key or keys referring to the same adapter class.

        Returns
        -------
        Callable[[type[AdapterT]], type[AdapterT]]
            Decorator that records and returns the supplied class
            unchanged.

        Raises
        ------
        ValueError
            If a key is already registered to a different adapter class.
        """
        keys = [name]
        if alias is not None:
            keys.extend([alias] if isinstance(alias, str) else alias)

        def decorate(subclass: type[AdapterT]) -> type[AdapterT]:
            """Register ``subclass`` under the configured keys.

            Parameters
            ----------
            subclass : type[AdapterT]
                Concrete runtime adapter class to bind in ``cls.registry``.

            Returns
            -------
            type[AdapterT]
                ``subclass`` unchanged after registration.

            Raises
            ------
            ValueError
                If any key is already bound to a different adapter class.
            """
            for key in keys:
                existing = cls.registry.get(key)
                if existing is not None and existing is not subclass:
                    raise ValueError(
                        f"Adapter key {key!r} is already registered to"
                        f" {existing.__name__}."
                    )
            for key in keys:
                cls.registry[key] = subclass
            return subclass

        return decorate

    def __init__(self, bundle: MLFFTrainBundle, root: Path) -> None:
        self.bundle: MLFFTrainBundle = bundle
        self.root: Path = root
        if bundle.files is None:
            raise ValueError(
                "Bundle has not been packaged; call write_submit_folder first."
            )
        self.files: MLFFBundleFiles = bundle.files

    @property
    def spec(self) -> MLFFSpec:
        """Return the nested MLFF specification.

        Returns
        -------
        MLFFSpec
            Model specification stored in ``self.bundle.mlff_spec``.
        """
        return self.bundle.mlff_spec

    @property
    def training_unit(self) -> TrainingUnit:
        """Return the nested benchmark data unit.

        Returns
        -------
        TrainingUnit
            Dataset unit stored in ``self.bundle.training_unit``.
        """
        return self.bundle.training_unit

    @property
    def trained_model_path(self) -> str:
        """Return the fine-tuned model path recorded in
        training_output_files.

        The path is relative to the bundle root. Only fine-tuning
        bundles have this entry; zero-shot evaluation uses
        files.pretrained_model instead.

        Returns
        -------
        str
            Bundle-relative path to the exported fine-tuned model.

        Raises
        ------
        KeyError
            If ``"trained_model"`` is absent from
            ``self.files.training_output_files`` (for example, on a
            zero-shot bundle).
        """
        return self.files.training_output_files["trained_model"]

    def input_path(self, key: str) -> str:
        """Return a recorded training input path, relative to the bundle
        root.

        Parameters
        ----------
        key : str
            Entry name in ``self.files.training_input_files`` (such as
            ``"train"``, ``"validation"``, ``"config"``, or
            ``"script"``).

        Returns
        -------
        str
            Bundle-relative path string mapped to ``key``.

        Raises
        ------
        KeyError
            If ``key`` is not present in
            ``self.files.training_input_files``.
        """
        return self.files.training_input_files[key]

    def output_path(self, key: str) -> str:
        """Return a recorded training output path, relative to the
        bundle root.

        Parameters
        ----------
        key : str
            Entry name in ``self.files.training_output_files`` (such as
            ``"trained_model"``, ``"training_log"``, or
            ``"native_outputs"``).

        Returns
        -------
        str
            Bundle-relative path string mapped to ``key``.

        Raises
        ------
        KeyError
            If ``key`` is not present in
            ``self.files.training_output_files``.
        """
        return self.files.training_output_files[key]

    @abstractmethod
    def _training_file_contents(self, training_stress: bool) -> dict[str, str]:
        """Create native training config contents without importing
        backends or training.

        Implementations may read copied inputs, including text model
        headers, below root. They must not write files.

        Parameters
        ----------
        training_stress : bool
            Whether the training data contain stress labels.

        Returns
        -------
        dict[str, str]
            Bundle-relative filenames mapped to their complete text
            contents.
        """
        return {}

    @abstractmethod
    def _training_commands(self, training_stress: bool) -> tuple[str, ...]:
        """Native training commands to be used in running script.

        Does not contain prepare_training.

        Parameters
        ----------
        training_stress : bool
            Whether to enable native stress/virial training controls.

        Returns
        -------
        tuple[str, ...]
            Bash command lines run from the bundle root. Commands must
            leave the trained model at trained_model_path for subsequent
            evaluation.
        """
        raise NotImplementedError

    def training_file_contents(self, training_stress: bool) -> dict[str, str]:
        """Return native configs and an optional training script as
        text.

        Keys are paths relative to root, recorded as config and script
        in files.training_input_files. Values contain the complete file
        contents; this method writes nothing. Copied datasets and model
        headers may be read, so inputs must have been copied before
        preparation calls it.

        The script redirects backend output to the recorded training
        log. Python
        API backends supply no shell commands and return no script
        entry.

        Parameters
        ----------
        training_stress : bool
            Enables stress losses when labels are present.

        Returns
        -------
        dict[str, str]
            Bundle-relative filenames mapped to their complete text
            contents.
        """
        contents = self._training_file_contents(training_stress)
        lines = self._training_commands(training_stress)
        if lines:
            contents[self.input_path("script")] = (
                "#!/usr/bin/env bash\nset -euo pipefail\n{\n"
                + "\n".join(lines)
                + "\n} > "
                + shlex.quote(self.output_path("training_log"))
                + " 2>&1\n"
            )
        return contents

    def prepare_training(self) -> None:
        """Prepare backend inputs after native configs have been
        written.

        The runner calls this before training. Adapters may convert
        datasets or resolve checkpoint settings; the default needs no
        extra preparation. No model is trained and no value is returned.
        """

    def prepare_evaluation(self) -> None:
        """Prepare any host-specific model export required for
        evaluation.

        The pipeline runner calls this hook after training completes and
        before ``run_evaluation`` builds the ASE calculator. Subclasses
        whose backends require freezing or exporting a temporary
        evaluation artifact (such as DeepMD adapters) override this
        method and clean up the temporary file in
        ``cleanup_evaluation``. The default implementation is a no-op
        and returns ``None``.
        """

    def cleanup_evaluation(self) -> None:
        """Remove the temporary evaluation model, including after failed
        runs.

        Deletes the file at ``self.root / self.files.evaluation_model``
        when ``evaluation_model`` is configured and ignores missing
        files.

        Raises
        ------
        OSError
            If an existing temporary evaluation model cannot be unlinked.
        """
        if self.files.evaluation_model is not None:
            temporary = self.root / self.files.evaluation_model
            temporary.unlink(missing_ok=True)
            logger.debug("Removed temporary evaluation model %s", temporary)

    def train(self) -> None:
        """Run the prepared native training script and retain its
        training log.

        Commands run from the bundle root using the current Python
        interpreter. Returns None on success; a failed command raises
        CalledProcessError. Backends with Python training APIs may
        override this method.

        Raises
        ------
        KeyError
            If the bundle has no ``"script"`` entry in
            ``training_input_files``.
        subprocess.CalledProcessError
            If the native training script exits with a non-zero status.
        OSError
            If ``bash`` or the working directory cannot be launched.
        """
        subprocess.run(
            ["bash", self.input_path("script")],
            cwd=self.root,
            env={**os.environ, "PYTHON_BIN": sys.executable},
            check=True,
        )
