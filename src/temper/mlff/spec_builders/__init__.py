"""Concrete specification builders for TEMPER's supported MLFF families."""

from __future__ import annotations

from temper.mlff.spec_builders.base import (
    BaseSpecBuilder,
    pretrained_model_defaults,
    pretrained_model_variants,
)
from temper.mlff.spec_builders.deepmd import DPA4CSpecBuilder, DPA4SpecBuilder
from temper.mlff.spec_builders.mace import MACESpecBuilder
from temper.mlff.spec_builders.mattersim import MatterSimSpecBuilder
from temper.mlff.spec_builders.nep89 import NEP89SpecBuilder
from temper.mlff.spec_builders.sevennet import SevenNetSpecBuilder


def mlff_spec_builder_factory(mlff_type: str) -> type[BaseSpecBuilder]:
    """Return the registered builder class for an MLFF family key.

    Parameters
    ----------
    mlff_type : str
        Registered MLFF family identifier or alias (for example,
        ``"mace"``, ``"dpa4"``, ``"dpa4c"``, ``"mattersim"``,
        ``"nep89"``, or ``"sevennet"``).

    Returns
    -------
    type[BaseSpecBuilder]
        Concrete specification builder class registered for
        ``mlff_type``.

    Raises
    ------
    ValueError
        If ``mlff_type`` is not registered in
        ``BaseSpecBuilder.registry``.
    """
    try:
        return BaseSpecBuilder.registry[mlff_type]
    except KeyError as error:
        raise ValueError(f"Unsupported MLFF type {mlff_type!r}.") from error


__all__ = [
    "BaseSpecBuilder",
    "DPA4CSpecBuilder",
    "DPA4SpecBuilder",
    "MACESpecBuilder",
    "MatterSimSpecBuilder",
    "NEP89SpecBuilder",
    "SevenNetSpecBuilder",
    "mlff_spec_builder_factory",
    "pretrained_model_defaults",
    "pretrained_model_variants",
]
