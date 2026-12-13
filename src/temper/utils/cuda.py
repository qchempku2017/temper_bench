"""Require a visible CUDA GPU on the execution host."""

from __future__ import annotations

import os
import shutil
import subprocess


_CUDA_DISABLED_VALUES: frozenset[str] = frozenset({"", "-1", "nodevfiles"})
_CUDA_REQUIRED_MESSAGE: str = (
    "MLFF execution requires a visible NVIDIA CUDA GPU."
)


def _cuda_disabled_by_env() -> bool:
    """Return whether ``CUDA_VISIBLE_DEVICES`` explicitly hides all GPUs.

    Returns
    -------
    bool
        ``True`` when ``CUDA_VISIBLE_DEVICES`` is set to an empty string,
        ``"-1"``, or ``"NoDevFiles"`` (ignoring surrounding whitespace and
        letter case); ``False`` otherwise.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return False
    return raw.strip().lower() in _CUDA_DISABLED_VALUES


def cuda_available() -> bool:
    """Check whether the execution host reports available CUDA devices.

    Returns
    -------
    bool
        ``False`` when ``CUDA_VISIBLE_DEVICES`` disables GPU visibility
        (empty, ``"-1"``, or ``"NoDevFiles"``). Otherwise, use
        ``torch.cuda.is_available()`` when PyTorch is installed. If PyTorch is
        unavailable, return ``True`` only when ``nvidia-smi -L`` succeeds
        within 10 seconds and reports at least one device; return ``False``
        when that executable is absent.

    Raises
    ------
    OSError
        If the ``nvidia-smi`` fallback is found but cannot be executed.
    subprocess.TimeoutExpired
        If ``nvidia-smi -L`` does not finish within 10 seconds.

    Notes
    -----
    PyTorch is imported only when this function is called. The ``nvidia-smi``
    fallback checks the host driver, not compatibility with a particular
    Python model package.
    """
    if _cuda_disabled_by_env():
        return False
    try:
        import torch
    except ImportError:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return False
        result = subprocess.run(
            [executable, "-L"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    return bool(torch.cuda.is_available())


def require_cuda() -> None:
    """Require CUDA availability before starting a GPU calculation.

    Uses :func:`cuda_available`, including its ``nvidia-smi`` fallback when
    PyTorch is absent. Returns ``None`` when the check succeeds.

    Raises
    ------
    RuntimeError
        If CUDA is disabled or no available CUDA device is reported.
    OSError
        If the ``nvidia-smi`` fallback cannot be executed.
    subprocess.TimeoutExpired
        If ``nvidia-smi -L`` does not finish within 10 seconds.
    """
    if not cuda_available():
        raise RuntimeError(_CUDA_REQUIRED_MESSAGE)


def torch_device() -> str:
    """Return the CUDA device name after checking the PyTorch runtime.

    Returns
    -------
    str
        ``'cuda'``, referring to PyTorch's default visible CUDA device. No CPU
        or MPS fallback is selected, and ``CUDA_VISIBLE_DEVICES`` is not
        modified.

    Raises
    ------
    ImportError
        If PyTorch is not installed. It is imported only when called.
    RuntimeError
        If ``CUDA_VISIBLE_DEVICES`` disables GPU visibility (empty, ``"-1"``,
        or ``"NoDevFiles"``), or PyTorch reports that CUDA is unavailable.
    """
    import torch

    if _cuda_disabled_by_env() or not torch.cuda.is_available():
        raise RuntimeError(_CUDA_REQUIRED_MESSAGE)
    return "cuda"
