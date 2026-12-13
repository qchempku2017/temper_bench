"""Persisted configuration schema for QUESTS descriptor and entropy
computation."""

from __future__ import annotations

import math
import multiprocessing as mp
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from temper.schemas.base import MSONableModel


class QuestsAdapterConfig(MSONableModel):
    """Typed configuration for the QUESTS adapter.

    The split seed controls the random starting frames. QUESTS then
    ranks the remaining frames by the information they add to the
    current training set. Random sampling also uses these descriptors
    to report entropy, so you can compare the two selection methods.

    Parameters
    ----------
    descriptor_k : int, optional
        Number of nearest neighbors ``k`` used by the QUESTS per-atom
        descriptor. The concatenated descriptor has ``2*k - 1`` columns. Must
        be at least 2. Defaults to 32.
    descriptor_cutoff : float, optional
        Cutoff radius (in Angstrom) of the descriptor weight function. Must be
        positive and finite. Defaults to 5.0.
    descriptor_dtype : Literal["float32", "float64"], optional
        Floating-point dtype of the computed descriptors and, for the GPU
        route, of the torch tensors passed to the QUESTS backend. Defaults to
        ``"float64"`` to reduce distance-cancellation error and Gaussian-kernel
        underflow. ``"float32"`` uses less memory and may be faster, especially
        on GPUs with limited float64 throughput, but is more susceptible to
        non-finite entropy results.
    compute_descriptor_chunk_size : int, optional
        Number of frames processed together when computing descriptors.
        Smaller chunks reduce the memory needed during that calculation.
        The final descriptors still cover the full pool. Defaults to 200.
    entropy_bandwidth : float, optional
        Bandwidth ``h`` of the Gaussian kernel used by the QUESTS entropy
        adapter. Must be positive and finite. Defaults to 0.015.
    entropy_batch_size : int, optional
        Maximum batch size used by the QUESTS backend when batching distance
        computations. Must be positive. Defaults to 4000 as a compromise
        between compute utilization, quadratic distance-tile memory, and
        numerical stability. Larger batches can reduce dispatch overhead but
        require substantially more memory.
    device : Literal["cpu", "gpu", "auto"], optional
        Which QUESTS backend route to use. ``"cpu"`` never imports or
        initializes a torch GPU backend; ``"gpu"`` requires an available
        CUDA/ROCm PyTorch device and raises
        :class:`temper.splitting.quests_adapter.QuestsUnavailableError`
        otherwise; ``"auto"`` uses the GPU route when
        ``torch.cuda.is_available()`` is true and falls back to the CPU route
        otherwise. This availability-only check does not preflight PyTorch
        kernel support for the GPU architecture, and a later kernel-launch
        failure does not trigger a CPU fallback. Defaults to ``"auto"``.
    gpu_device : str or None, optional
        Optional torch device string (e.g. ``"cuda:0"``) used by the GPU route.
        ROCm builds use the same ``"cuda"`` spelling. Must be ``None`` when
        ``device == "cpu"``. Defaults to ``None``.
    numba_threads : int or None, optional
        Optional number of threads for the numba parallel sections of the CPU
        descriptor/entropy kernels. ``None`` uses half of the available CPU
        threads (capped between 1 and 8). The results are deterministic
        regardless of this value.

    Attributes
    ----------
    descriptor_k : int
        Number of nearest neighbors ``k`` used by the QUESTS per-atom
        descriptor.
    descriptor_cutoff : float
        Cutoff radius (in Angstrom) of the descriptor weight function.
    descriptor_dtype : Literal["float32", "float64"]
        Floating-point dtype of computed descriptors and GPU tensors.
    compute_descriptor_chunk_size : int
        Number of frames processed per descriptor computation chunk.
    entropy_bandwidth : float
        Bandwidth ``h`` of the Gaussian kernel used by QUESTS entropy.
    entropy_batch_size : int
        Maximum batch size used when batching distance computations.
    device : Literal["cpu", "gpu", "auto"]
        Configured QUESTS backend device route.
    gpu_device : str or None
        Optional PyTorch CUDA/ROCm device string for the GPU route.
    numba_threads : int
        Number of worker threads configured for CPU numba kernels (between 1
        and 8).

    Raises
    ------
    ValueError
        If an option is unknown, a numerical setting is outside the ranges
        above or a GPU identifier accompanies a CPU-only configuration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    descriptor_k: int = Field(default=32, ge=2)
    descriptor_cutoff: float = Field(default=5.0, gt=0)
    descriptor_dtype: Literal["float32", "float64"] = "float64"
    compute_descriptor_chunk_size: int = Field(default=200, gt=0)
    entropy_bandwidth: float = Field(default=0.015, gt=0)
    entropy_batch_size: int = Field(default=4000, gt=0)
    device: Literal["cpu", "gpu", "auto"] = "auto"
    gpu_device: str | None = None
    numba_threads: int = Field(
        default_factory=lambda: min(8, max(1, mp.cpu_count() // 2)),
        ge=1,
        le=8,
    )

    @field_validator("descriptor_cutoff", "entropy_bandwidth")
    @classmethod
    def validate_finite_float(cls, value: float) -> float:
        """Reject non-finite numeric configuration values.

        Parameters
        ----------
        value : float
            Candidate positive float configuration value.

        Returns
        -------
        float
            Validated finite floating-point value.

        Raises
        ------
        ValueError
            If ``value`` is NaN or infinite.
        """
        if not math.isfinite(value):
            raise ValueError(f"value must be finite, got {value}.")
        return value

    @field_validator("numba_threads", mode="before")
    @classmethod
    def clip_numba_threads(cls, value: int | None) -> int:
        """Default and cap the number of numba worker threads.

        Parameters
        ----------
        value : int or None
            Requested thread count, or ``None`` to use half of the available
            CPU cores.

        Returns
        -------
        int
            Positive thread count capped at 8.

        Raises
        ------
        ValueError
            If ``value`` is provided and is not a positive integer.
        """
        if value is None:
            return min(8, max(1, mp.cpu_count() // 2))
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"numba_threads must be an integer or None, got {value!r}."
            )
        if value < 1:
            raise ValueError(
                f"numba_threads must be positive when set, got {value}."
            )
        return min(8, value)

    @field_validator("gpu_device")
    @classmethod
    def validate_gpu_device(cls, value: str | None) -> str | None:
        """Require an explicit GPU device string to contain text.

        Parameters
        ----------
        value : str or None
            Optional PyTorch GPU device string.

        Returns
        -------
        str or None
            Validated device string or ``None``.

        Raises
        ------
        ValueError
            If ``value`` is an empty or whitespace-only string.
        """
        if value is not None and not value.strip():
            raise ValueError(
                "gpu_device must be a non-empty device string when set."
            )
        return value

    @model_validator(mode="after")
    def validate_device_consistency(self) -> QuestsAdapterConfig:
        """Disallow GPU configuration when the CPU route is selected.

        Returns
        -------
        QuestsAdapterConfig
            This validated configuration instance.

        Raises
        ------
        ValueError
            If ``device == "cpu"`` while ``gpu_device`` is not ``None``.
        """
        if self.device == "cpu" and self.gpu_device is not None:
            raise ValueError(
                "gpu_device must be None when device == 'cpu'; "
                "the CPU route never initializes a GPU backend."
            )
        return self
