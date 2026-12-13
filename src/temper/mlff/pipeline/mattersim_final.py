"""Launch MatterSim 1.2.5 with final-step weights instead of averaged
weights.

The native training CLI does not expose ema_decay. This process-local
override sets decay to zero before its Potential is constructed; no
installed source is changed. All command-line arguments are passed to
the native CLI unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable
import runpy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _main() -> None:
    """Run ``mattersim.training.finetune_mattersim`` with EMA decay forced
    to zero.

    Temporarily replaces ``mattersim.forcefield.potential.ExponentialMovingAverage``
    in the current process so that ``last_model.pth`` stores the exact
    final-step weights rather than an exponential moving average, then
    restores the original attribute on exit.
    """
    from torch_ema import ExponentialMovingAverage
    from mattersim.forcefield import potential

    class _FinalStepAverage(ExponentialMovingAverage):
        """Process-local EMA replacement that disables weight averaging.

        Parameters
        ----------
        parameters : Iterable[torch.Tensor]
            Model parameters tracked by the moving average.
        decay : float
            Requested EMA decay factor from MatterSim (ignored and
            replaced with ``0.0``).
        use_num_updates : bool, default True
            Forwarded to ``ExponentialMovingAverage.__init__``.
        """

        def __init__(
            self,
            parameters: Iterable[torch.Tensor],
            decay: float,
            use_num_updates: bool = True,
        ) -> None:
            # Decay zero makes each update retain the current weights
            # exactly.
            super().__init__(
                parameters, decay=0.0, use_num_updates=use_num_updates
            )

    original = potential.ExponentialMovingAverage
    potential.ExponentialMovingAverage = _FinalStepAverage
    try:
        runpy.run_module(
            "mattersim.training.finetune_mattersim", run_name="__main__"
        )
    finally:
        potential.ExponentialMovingAverage = original


if __name__ == "__main__":
    _main()
