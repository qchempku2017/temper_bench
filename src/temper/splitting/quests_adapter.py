"""Adapts the QUESTS backend to compute per-atom descriptors, entropy,
and information gain.

It validates persisted configuration and manages lazy CPU or GPU backend
access.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import logging
from typing import Any, Literal
import math
import time
import threading
import warnings

import numpy as np
from ase import Atoms

from temper.schemas.quests_adapter import QuestsAdapterConfig
from temper.logging import (
    BackendFallbackWarning,
    DataQualityWarning,
    format_elapsed,
    progress_task,
)

logger = logging.getLogger(__name__)
_WARNED_BACKEND_FALLBACKS: set[str] = set()
_BACKEND_WARNING_LOCK = threading.Lock()


def _warn_backend_fallback_once(message: str) -> None:
    """Emit one fallback warning for each distinct backend failure
    reason.

    Parameters
    ----------
    message : str
        Warning message describing the backend fallback reason.

    Warns
    -----
    BackendFallbackWarning
        If ``message`` has not yet been emitted in the current process.
    """
    with _BACKEND_WARNING_LOCK:
        if message in _WARNED_BACKEND_FALLBACKS:
            return
        _WARNED_BACKEND_FALLBACKS.add(message)
    warnings.warn(
        message,
        BackendFallbackWarning,
        stacklevel=3,
    )


class QuestsUnavailableError(RuntimeError):
    """Raised when a requested QUESTS backend route is not available.

    Raised when the GPU route is explicitly requested but torch is not
    installed or no supported CUDA/ROCm device is available, or when an
    ``"auto"`` route cannot fall back. The CPU route never raises this
    error.
    """


class QuestsNumericalError(RuntimeError):
    """Raised when the QUESTS backend returns invalid numerical output.

    Raised when descriptor computation returns a non-finite value, when
    ``entropy``/``delta_entropy`` return ``NaN``, or when a backend
    result has an unexpected shape. Infinite entropy values are retained
    with a :class:`temper.logging.DataQualityWarning` because positive
    infinite differential entropy remains meaningful for
    maximum-information selection.
    """


@dataclass(frozen=True, eq=False)
class QuestsDescriptorsStorage:
    """Storage of per-frame slices of concatenated per-atom QUESTS
    descriptors.

    Stores the concatenated per-atom descriptor matrix of a sequence of
    structures together with the row offsets of each structure, so any
    frame or any ordered subset of frames can be extracted as a
    contiguous descriptor matrix without re-running the descriptor
    computation.

    Parameters
    ----------
    values : np.ndarray
        Concatenated per-atom descriptor matrix of shape
        ``(total_atoms, n_dims)``; frame ``i`` occupies rows
        ``frame_offsets[i]:frame_offsets[i + 1]``.
    frame_offsets : tuple[int, ...]
        ``n_frames + 1`` strictly increasing row offsets;
        ``frame_offsets[0] == 0`` and
        ``frame_offsets[n_frames] == values.shape[0]``.
    quests_adapter_config : QuestsAdapterConfig
        Configuration of the QUESTS adapter used to compute the
        descriptors. Used to validate that the descriptors can be reused.

    Attributes
    ----------
    values : np.ndarray
        Concatenated per-atom descriptor matrix of shape
        ``(total_atoms, n_dims)``.
    frame_offsets : tuple[int, ...]
        ``n_frames + 1`` strictly increasing row offsets.
    quests_adapter_config : QuestsAdapterConfig
        Configuration of the QUESTS adapter used to compute the
        descriptors.
    """

    values: np.ndarray
    frame_offsets: tuple[int, ...]
    quests_adapter_config: QuestsAdapterConfig

    def __post_init__(self) -> None:
        """Validate the descriptor matrix and the frame offsets.

        Raises
        ------
        ValueError
            If ``values`` is not a 2D matrix, if ``frame_offsets`` has
            fewer than 2 entries, is not strictly increasing, does not
            start at 0, or does not end at ``values.shape[0]``.
        """
        if self.values.ndim != 2:
            raise ValueError(
                "QuestsDescriptorsStorage values must be a 2D matrix, got "
                f"shape {self.values.shape}."
            )
        # Offsets delimit frames, not individual descriptor rows. There
        # is no fixed relation between their count and ``values.shape[0]``
        # because a frame may contain any positive number of atoms.
        if len(self.frame_offsets) < 2:
            raise ValueError(
                "frame_offsets must contain at least 2 entries (one frame)."
            )
        offsets = list(self.frame_offsets)
        for i in range(1, len(offsets)):
            if offsets[i] <= offsets[i - 1]:
                raise ValueError(
                    "frame_offsets must be strictly increasing; "
                    f"entry {i} is {offsets[i]} after {offsets[i - 1]}."
                )
        if offsets[0] != 0:
            raise ValueError(
                f"frame_offsets must start at 0, got {offsets[0]}."
            )
        if offsets[-1] != self.values.shape[0]:
            raise ValueError(
                "The last frame offset must equal the number of descriptor "
                f"rows; got {offsets[-1]} vs {self.values.shape[0]}."
            )

    @property
    def n_frames(self) -> int:
        """Number of frames in this descriptor set.

        Returns
        -------
        int
            Total frame count.
        """
        return len(self.frame_offsets) - 1

    @property
    def n_dims(self) -> int:
        """Number of descriptor dimensions per atom.

        Returns
        -------
        int
            Descriptor feature dimension.
        """
        return self.values.shape[1]

    @cached_property
    def frame_atom_counts(self) -> tuple[int, ...]:
        """Number of atoms in each frame, in frame order.

        Notice: this is a cached property, so it is computed only once.

        Returns
        -------
        tuple[int, ...]
            Per-frame atom counts in frame order.
        """
        return tuple(
            self.frame_offsets[i + 1] - self.frame_offsets[i]
            for i in range(self.n_frames)
        )

    def get_one_frame(self, frame_index: int) -> np.ndarray:
        """Return the descriptor rows of a single frame.

        Parameters
        ----------
        frame_index : int
            Zero-based non-negative frame index in ``[0, n_frames)``.

        Returns
        -------
        np.ndarray
            Per-atom descriptor matrix of shape ``(n_atoms, n_dims)``
            for the frame.

        Raises
        ------
        IndexError
            If ``frame_index`` is negative or greater than or equal to
            ``n_frames``.
        """
        if frame_index < 0 or frame_index >= self.n_frames:
            raise IndexError(
                f"frame_index {frame_index} is out of bounds for "
                f"{self.n_frames} frame(s)."
            )
        return self.values[
            self.frame_offsets[frame_index] : self.frame_offsets[
                frame_index + 1
            ]
        ]

    def get_multiple_frames(self, frame_indices: list[int]) -> np.ndarray:
        """Return the concatenated descriptor rows of an ordered subset.

        Parameters
        ----------
        frame_indices : list[int]
            Ordered frame indices; the result concatenates their
            per-atom descriptor rows in this order.

        Returns
        -------
        np.ndarray
            Per-atom descriptor matrix of shape ``(sum of atoms,
            n_dims)``.

        Raises
        ------
        ValueError
            If ``frame_indices`` is empty.
        """
        indices = list(frame_indices)
        if not indices:
            raise ValueError(
                "get_multiple_frames requires at least one frame index."
            )
        return np.concatenate(
            [self.get_one_frame(index) for index in indices], axis=0
        )


class QuestsAdapter:
    """Explicit CPU/GPU adapter for the QUESTS descriptor and entropy backend.

    Wraps the verified ``quests`` import surface behind typed methods
    that resolve the configured device route, deliberately convert
    arrays/tensors, reject NaN backend output, and warn while retaining
    infinite entropy output. All ``quests`` imports are lazy and
    performed only when a concrete route is used, so the CPU route never
    imports torch/CUDA.

    Parameters
    ----------
    config : QuestsAdapterConfig
        The persistent configuration for the descriptor, entropy, device,
        and reproducibility parameters.

    Attributes
    ----------
    config : QuestsAdapterConfig
        The persistent configuration for the descriptor, entropy, device,
        and reproducibility parameters.
    """

    def __init__(self, config: QuestsAdapterConfig) -> None:
        """Construct an adapter for a given configuration.

        Parameters
        ----------
        config : QuestsAdapterConfig
            Configuration controlling descriptor computation, entropy
            parameters, and backend device selection.
        """
        self.config = config
        self._cpu_backend: tuple[Any, Any] | None = None
        self._gpu_entropy: Any | None = None
        self._numba_threads_configured: bool = False
        self._resolved_device: Literal["cpu", "gpu"] | None = None

    # -- backend import boundaries (explicit, mockable at this level)
    # -------

    def _import_cpu_backend(self) -> tuple[Any, Any]:
        """Lazily import and return ``(descriptor, entropy)`` CPU
        modules.

        Importing these modules pulls in numba but never torch, keeping
        the CPU route free of any CUDA/torch initialization.

        Returns
        -------
        tuple[Any, Any]
            The ``(quests.descriptor, quests.entropy)`` module pair.

        Raises
        ------
        ImportError
            If ``quests`` or ``numba`` is not installed.
        """
        backend = self._cpu_backend
        if backend is None:
            try:
                import quests.descriptor as descriptor_module
                import quests.entropy as entropy_module
            except ModuleNotFoundError as error:
                if error.name in {"quests", "numba"}:
                    raise ImportError(
                        "Local data splitting requires pip install"
                        ' "temper-bench[preprocess]".'
                    ) from error
                raise

            backend = (descriptor_module, entropy_module)
            self._cpu_backend = backend
        return backend

    def _import_gpu_entropy(self) -> Any:
        """Lazily import and return the ``quests.gpu.entropy`` module.

        This module imports torch, so it is imported only by the GPU
        route.

        Returns
        -------
        Any
            The ``quests.gpu.entropy`` module.

        Raises
        ------
        ImportError
            If ``quests`` is not installed.
        """
        if self._gpu_entropy is None:
            try:
                import quests.gpu.entropy as gpu_entropy_module
            except ModuleNotFoundError as error:
                if error.name in {"quests", "quests.gpu", "quests.gpu.entropy"}:
                    raise ImportError(
                        "QUESTS GPU entropy requires pip install "
                        '"temper-bench[preprocess]" and a compatible PyTorch '
                        "build."
                    ) from error
                raise

            self._gpu_entropy = gpu_entropy_module
        return self._gpu_entropy

    # -- device resolution
    # --------------------------------------------------

    def _gpu_device_string(self) -> str:
        """Return the torch device string for the GPU route.

        Returns
        -------
        str
            Configured ``gpu_device`` string, or ``"cuda"`` when unset.
        """
        return (
            self.config.gpu_device
            if self.config.gpu_device is not None
            else "cuda"
        )

    def _assert_gpu_available(self) -> None:
        """Raise unless torch reports a GPU; do not launch a
        compatibility probe.

        Raises
        ------
        QuestsUnavailableError
            If ``torch`` is not installed or reports no usable CUDA/ROCm
            device.
        ValueError
            If ``config.gpu_device`` is not a valid available ``cuda``
            device string.
        """
        try:
            import torch  # noqa: PLC0415
        except ImportError as exc:
            raise QuestsUnavailableError(
                "The QUESTS GPU route requires torch, which is not installed. "
                "Install a PyTorch build compatible with your accelerator "
                "before TEMPER (see README), or use the 'temper-bench[gpu]' "
                "convenience extra only when PyPI's default torch build is "
                "suitable. Alternatively, configure device='cpu' or "
                "device='auto'."
            ) from exc
        if not torch.cuda.is_available():
            raise QuestsUnavailableError(
                "torch is installed but reports no usable CUDA/ROCm device. "
                "Check that the installed PyTorch build supports the GPU and "
                "driver, or install a compatible build. "
                "Configure device='cpu' or device='auto' to run on the CPU."
            )
        if self.config.gpu_device is not None:
            device_string = self.config.gpu_device
            if not device_string.startswith("cuda"):
                raise ValueError(
                    "The QUESTS GPU route requires a PyTorch 'cuda' device "
                    "string (ROCm builds use the same spelling), "
                    f"got {device_string!r}."
                )
            if device_string == "cuda":
                device_index = 0
            elif device_string.startswith("cuda:"):
                device_index_part = device_string[len("cuda:") :]
                if not (
                    device_index_part
                    and device_index_part.isascii()
                    and device_index_part.isdigit()
                ):
                    raise ValueError(
                        f"Invalid CUDA device string {device_string!r}."
                    )
                device_index = int(device_index_part)
            else:
                raise ValueError(
                    f"Invalid CUDA device string {device_string!r}."
                )
            if device_index >= torch.cuda.device_count():
                raise ValueError(
                    f"GPU device {device_string!r} is not available; "
                    f"torch reports {torch.cuda.device_count()} GPU device(s)."
                )

    def resolve_device(self) -> Literal["cpu", "gpu"]:
        """Resolve the configured device to a concrete backend route.

        Returns
        -------
        Literal["cpu", "gpu"]
            ``"cpu"`` when ``config.device == "cpu"``; ``"gpu"`` when
            ``config.device == "gpu"`` (raising
            :class:`QuestsUnavailableError` if the GPU is unavailable);
            and, for ``config.device == "auto"``, ``"gpu"`` when
            ``torch.cuda.is_available()`` is true with a documented
            fallback to ``"cpu"`` otherwise. This availability check
            does not verify that the installed PyTorch build contains
            kernels compatible with the GPU architecture; later
            kernel-launch errors propagate.

        Raises
        ------
        QuestsUnavailableError
            If ``config.device == "gpu"`` but torch or its GPU is
            unavailable.
        """
        cached_device = self._resolved_device
        if cached_device is not None:
            return cached_device

        if self.config.device == "cpu":
            resolved: Literal["cpu", "gpu"] = "cpu"
        elif self.config.device == "gpu":
            self._assert_gpu_available()
            resolved = "gpu"
        else:
            # config.device == "auto": documented CPU fallback when the
            # GPU is
            # unavailable. Warn once per call site through Python's
            # standard
            # warning filter because an unnoticed fallback can add
            # hours.
            try:
                self._assert_gpu_available()
            except QuestsUnavailableError as exc:
                _warn_backend_fallback_once(
                    "QUESTS device='auto' could not use a GPU and selected"
                    f" the CPU entropy backend instead ({exc}). This run may"
                    " be substantially slower."
                )
                resolved = "cpu"
            else:
                resolved = "gpu"

        self._resolved_device = resolved
        logger.debug(
            "Resolved QUESTS entropy backend to %s (requested=%s,"
            " gpu_device=%r).",
            resolved,
            self.config.device,
            self.config.gpu_device,
        )
        return resolved

    def _configure_numba_cpu_threads(self) -> None:
        """Apply ``config.numba_threads`` to the numba CPU kernels once.

        Raises
        ------
        ImportError
            If ``numba`` is not installed.
        """
        if self._numba_threads_configured:
            return
        try:
            import numba as nb
        except ModuleNotFoundError as error:
            raise ImportError(
                "Local data splitting requires pip install"
                ' "temper-bench[preprocess]".'
            ) from error

        nb.set_num_threads(self.config.numba_threads)
        self._numba_threads_configured = True

        # Avoid multi-threading in OMP, MKL, OpenBLAS, NumExpr, BLIS.
        import os

        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        os.environ["BLIS_NUM_THREADS"] = "1"

    # -- descriptor computation
    # ---------------------------------------------

    def compute_descriptors(
        self, frames: list[Atoms]
    ) -> QuestsDescriptorsStorage:
        """Compute per-frame QUESTS descriptors for a sequence of
        structures.

        The descriptors are always computed with the CPU numba
        descriptor module (``quests.descriptor.get_descriptors``), which
        is how QUESTS itself produces descriptors regardless of the
        entropy backend.

        Parameters
        ----------
        frames : list[Atoms]
            Non-empty sequence of ASE structures; each must contain at
            least one atom.

        Returns
        -------
        QuestsDescriptorsStorage
            Per-frame slices of the concatenated per-atom descriptors,
            aligned with ``frames`` order.

        Raises
        ------
        ValueError
            If ``frames`` is empty or any structure has no atoms.
        QuestsNumericalError
            If the descriptor matrix contains non-finite values.
        """
        if not frames:
            raise ValueError("structures must not be empty.")
        for index, atoms in enumerate(frames):
            if len(atoms) < 1:
                raise ValueError(
                    f"structure {index} contains no atoms; "
                    "QUESTS descriptors require at least one atom per frame."
                )

        chunks = []
        chunk_size = self.config.compute_descriptor_chunk_size
        n_chunks = math.ceil(len(frames) / chunk_size)
        with progress_task(
            logger,
            f"Computing descriptors for {len(frames)} frame(s)",
            total=len(frames),
            unit="frames",
            detail="initializing CPU descriptor backend",
        ) as progress:
            self._configure_numba_cpu_threads()
            descriptor_module, _ = self._import_cpu_backend()
            for chunk_index, start in enumerate(
                range(0, len(frames), chunk_size),
                start=1,
            ):
                chunk_frames = frames[start : start + chunk_size]
                chunk_atoms = sum(len(atoms) for atoms in chunk_frames)
                progress.update(
                    detail=f"descriptor chunk {chunk_index}/{n_chunks}"
                )
                chunk_started_at = time.monotonic()
                chunks.append(
                    descriptor_module.get_descriptors(
                        chunk_frames,
                        k=self.config.descriptor_k,
                        cutoff=self.config.descriptor_cutoff,
                        concat=True,
                        dtype=self.config.descriptor_dtype,
                    )
                )
                progress.advance(len(chunk_frames))
                logger.debug(
                    "Computed descriptor chunk %d/%d (%d frame(s), %d atom(s))"
                    " in %s.",
                    chunk_index,
                    n_chunks,
                    len(chunk_frames),
                    chunk_atoms,
                    format_elapsed(time.monotonic() - chunk_started_at),
                )
        values = np.concatenate(chunks, axis=0)
        if not np.all(np.isfinite(values)):
            raise QuestsNumericalError(
                "QUESTS descriptor computation returned non-finite values."
            )

        offsets = [0]
        for atoms in frames:
            offsets.append(offsets[-1] + len(atoms))
        return QuestsDescriptorsStorage(
            values=values,
            frame_offsets=tuple(offsets),
            quests_adapter_config=self.config,
        )

    # -- entropy adapter
    # --------------------------------------------------

    def _to_tensor(self, array: np.ndarray) -> Any:
        """Convert a descriptor array to a torch tensor on the GPU
        device.

        Deliberate conversion: the array is made contiguous and cast to
        the torch dtype matching ``config.descriptor_dtype`` on the
        resolved GPU device.

        Parameters
        ----------
        array : np.ndarray
            NumPy descriptor matrix to convert.

        Returns
        -------
        Any
            Contiguous ``torch.Tensor`` on the configured GPU device.

        Raises
        ------
        ImportError
            If ``torch`` is not installed.
        """
        import torch

        if self.config.descriptor_dtype == "float32":
            torch_dtype = torch.float32
        else:
            torch_dtype = torch.float64
        device = torch.device(self._gpu_device_string())
        return torch.as_tensor(
            np.ascontiguousarray(array, dtype=self.config.descriptor_dtype),
            dtype=torch_dtype,
            device=device,
        )

    @staticmethod
    def _validate_scalar_entropy_result(value: float, what: str) -> None:
        """Reject NaN and warn without rejecting an infinite scalar
        result.

        Parameters
        ----------
        value : float
            Scalar entropy value returned by the backend.
        what : str
            Name of the operation that produced ``value``.

        Raises
        ------
        QuestsNumericalError
            If ``value`` is NaN.

        Warns
        -----
        DataQualityWarning
            If ``value`` is positive or negative infinity.
        """
        if math.isnan(value):
            raise QuestsNumericalError(
                f"QUESTS {what} returned NaN; the value cannot be ranked or "
                "persisted reliably."
            )
        if math.isinf(value):
            infinity = "+inf" if value > 0 else "-inf"
            warnings.warn(
                f"QUESTS {what} returned an infinite scalar value "
                f"({infinity}). The value will be retained so selection can "
                "continue. Inspect the dataset for unusually dissimilar or "
                "malformed structures. To reduce numerical kernel underflow, "
                "consider a wider entropy_bandwidth, "
                "descriptor_dtype='float64', or a smaller "
                "entropy_batch_size; changing entropy_bandwidth changes the "
                "KDE and selection objective.",
                DataQualityWarning,
                stacklevel=3,
            )

    @staticmethod
    def _validate_array_entropy_result(values: np.ndarray, what: str) -> None:
        """Reject NaN and warn without rejecting infinite array
        entries.

        Parameters
        ----------
        values : np.ndarray
            1D array of differential entropy values returned by the
            backend.
        what : str
            Name of the operation that produced ``values``.

        Raises
        ------
        QuestsNumericalError
            If ``values`` contains any NaN entries.

        Warns
        -----
        DataQualityWarning
            If ``values`` contains any infinite entries.
        """
        nan_count = int(np.count_nonzero(np.isnan(values)))
        if nan_count:
            raise QuestsNumericalError(
                f"QUESTS {what} returned NaN values ({nan_count} of "
                f"{values.size}); NaN values cannot be ranked reliably."
            )

        positive_count = int(np.count_nonzero(np.isposinf(values)))
        negative_count = int(np.count_nonzero(np.isneginf(values)))
        infinite_count = positive_count + negative_count
        if infinite_count:
            warnings.warn(
                f"QUESTS {what} returned {infinite_count} infinite value(s) "
                f"out of {values.size} ({positive_count} +inf, "
                f"{negative_count} -inf). The values will be retained; +inf "
                "differential entropy is ranked as maximally informative. "
                "You may inspect the dataset for "
                "unusually dissimilar or malformed structures. To reduce "
                "numerical kernel underflow, consider a wider "
                "entropy_bandwidth, descriptor_dtype='float64', or a smaller "
                "entropy_batch_size; changing entropy_bandwidth changes the "
                "KDE and selection objective.",
                DataQualityWarning,
                stacklevel=3,
            )

    def get_entropy(self, descriptors: np.ndarray) -> float:
        """Compute the scalar QUESTS entropy of a descriptor matrix.

        Parameters
        ----------
        descriptors : np.ndarray
            Per-atom descriptor matrix of shape ``(N, d)`` with at least
            one row.

        Returns
        -------
        float
            The QUESTS entropy (in nats) of the descriptor set.

        Raises
        ------
        ValueError
            If ``descriptors`` is not a 2D matrix or is empty.
        QuestsNumericalError
            If the backend returns NaN.

        Warns
        -----
        DataQualityWarning
            If the backend returns an infinite value. The value is
            retained.
        """
        matrix = np.ascontiguousarray(
            np.asarray(descriptors, dtype=self.config.descriptor_dtype)
        )
        if matrix.ndim != 2:
            raise ValueError(
                f"descriptors must be a 2D matrix, got shape {matrix.shape}."
            )
        if matrix.shape[0] == 0:
            raise ValueError("entropy requires at least one descriptor row.")

        if self.resolve_device() == "cpu":
            _, entropy_module = self._import_cpu_backend()
            value = entropy_module.entropy(
                matrix,
                h=self.config.entropy_bandwidth,
                batch_size=self.config.entropy_batch_size,
            )
            result = float(value)
        else:
            entropy_module = self._import_gpu_entropy()
            tensor = self._to_tensor(matrix)
            value = entropy_module.entropy(
                tensor,
                h=self.config.entropy_bandwidth,
                batch_size=self.config.entropy_batch_size,
                device=self._gpu_device_string(),
            )
            result = float(value.detach().cpu().item())

        self._validate_scalar_entropy_result(result, "entropy")
        return result

    def delta_entropy(
        self,
        candidate: np.ndarray,
        reference: np.ndarray,
    ) -> np.ndarray:
        """Compute per-atom differential entropy of candidates given a
        reference.

        Both the CPU and GPU ``quests`` backends take the test/candidate
        set as the first argument and the reference set as the second
        argument; this adapter preserves that order.

        Parameters
        ----------
        candidate : np.ndarray
            Candidate descriptor matrix of shape ``(M, d)``.
        reference : np.ndarray
            Reference (selected) descriptor matrix of shape ``(N, d)``.

        Returns
        -------
        np.ndarray
            Float64 array of shape ``(M,)`` with the differential
            entropy ``-log(p_y)`` of each candidate row given the
            reference.

        Raises
        ------
        ValueError
            If either matrix is not 2D, is empty, or has a different
            feature dimension than the other.
        QuestsNumericalError
            If the backend returns NaN values or an unexpected shape.

        Warns
        -----
        DataQualityWarning
            If the backend returns infinite values. They are retained.
        """
        candidate_matrix = np.ascontiguousarray(
            np.asarray(candidate, dtype=self.config.descriptor_dtype)
        )
        reference_matrix = np.ascontiguousarray(
            np.asarray(reference, dtype=self.config.descriptor_dtype)
        )
        if candidate_matrix.ndim != 2 or reference_matrix.ndim != 2:
            raise ValueError(
                "candidate and reference must be 2D matrices, got "
                f"{candidate_matrix.shape} and {reference_matrix.shape}."
            )
        if candidate_matrix.shape[0] == 0 or reference_matrix.shape[0] == 0:
            raise ValueError(
                "candidate and reference must each contain at least one row."
            )
        if candidate_matrix.shape[1] != reference_matrix.shape[1]:
            raise ValueError(
                "candidate and reference must have the same feature "
                f"dimension; got {candidate_matrix.shape[1]} vs "
                f"{reference_matrix.shape[1]}."
            )

        if self.resolve_device() == "cpu":
            _, entropy_module = self._import_cpu_backend()
            result = np.asarray(
                entropy_module.delta_entropy(
                    candidate_matrix,
                    reference_matrix,
                    h=self.config.entropy_bandwidth,
                    batch_size=self.config.entropy_batch_size,
                ),
                dtype=np.float64,
            )
        else:
            entropy_module = self._import_gpu_entropy()
            candidate_tensor = self._to_tensor(candidate_matrix)
            reference_tensor = self._to_tensor(reference_matrix)
            value = entropy_module.delta_entropy(
                candidate_tensor,
                reference_tensor,
                h=self.config.entropy_bandwidth,
                batch_size=self.config.entropy_batch_size,
                device=self._gpu_device_string(),
            )
            result = np.asarray(
                value.detach().cpu().numpy(),
                dtype=np.float64,
            )

        if result.shape != (candidate_matrix.shape[0],):
            raise QuestsNumericalError(
                "QUESTS delta_entropy returned shape "
                f"{result.shape}, expected {(candidate_matrix.shape[0],)}."
            )
        self._validate_array_entropy_result(result, "delta_entropy")
        return result


def compute_information_gain_per_candidate_frame(
    descriptors: QuestsDescriptorsStorage,
    adapter: QuestsAdapter,
    selected_frame_indices: list[int],
    candidate_frame_indices: list[int],
) -> np.ndarray:
    """Return the QUESTS information gain of adding each of the
    candidate frames.

    Parameters
    ----------
    descriptors : QuestsDescriptorsStorage
        Descriptor slices for the full pool.
    adapter : QuestsAdapter
        Entropy adapter.
    selected_frame_indices : list[int]
        Indices of selected frames in structure pool (i.e, descriptors),
        respecting selection order.
    candidate_frame_indices : list[int]
        Indices of candidate frames in structure pool (i.e,
        descriptors).

    Returns
    -------
    np.ndarray
        Per-frame QUESTS information gains, which may be negative or
        infinite.

    Raises
    ------
    QuestsNumericalError
        If the backend returns NaN values or summing per-atom
        differential entropies produces NaN (for example, combining
        ``+inf`` and ``-inf`` within one frame).
    """
    candidate_descriptors = descriptors.get_multiple_frames(
        candidate_frame_indices
    )

    reference_descriptors = descriptors.get_multiple_frames(
        selected_frame_indices
    )
    deltas_per_atom = adapter.delta_entropy(
        candidate_descriptors, reference_descriptors
    )

    deltas_per_structure = []
    atom_index = 0
    for i in candidate_frame_indices:
        n_atoms = descriptors.frame_atom_counts[i]
        deltas_per_structure.append(
            np.sum(deltas_per_atom[atom_index : atom_index + n_atoms])
        )
        atom_index += n_atoms
    result = np.asarray(deltas_per_structure, dtype=np.float64)
    if np.any(np.isnan(result)):
        raise QuestsNumericalError(
            "Summing per-atom QUESTS delta_entropy values produced NaN "
            "(for example, from combining +inf and -inf within a single "
            "frame)."
        )
    return result
