"""Geometry of parallel surface or interface planes in one frame."""

from __future__ import annotations

import math

from pydantic import ConfigDict, field_validator

from temper.schemas.base import FiniteFloat, MSONableModel


class FramePlanes(MSONableModel):
    """Record the planar boundary geometry detected in one reference frame.

    Used by regional force error metrics (``surface_force_errors`` and
    ``interface_force_errors``) to store the detected plane orientation and
    signed plane positions so atom classifications can be inspected or
    reproduced without re-running plane detection.

    Parameters
    ----------
    normal : tuple[float, float, float]
        Three-component Cartesian unit normal vector ``(n_x, n_y, n_z)`` in
        the reference structure's coordinate system. Canonicalized so the
        first non-zero Miller index in ``{-1, 0, 1}`` is ``+1``.
    offsets_angstrom : tuple[float, ...]
        Non-empty tuple of signed projections ``r . normal`` from the
        Cartesian origin to each detected boundary plane, in angstroms.
        Contains two plane offsets for both two-sided slab terminations and
        periodic solid-solid bilayers. For periodic stacking axes, offsets
        are reduced into one repeat period ``[0, L)``.

    Attributes
    ----------
    normal : tuple[FiniteFloat, FiniteFloat, FiniteFloat]
        Cartesian unit normal vector in the reference frame.
    offsets_angstrom : tuple[FiniteFloat, ...]
        Signed projections from the cell origin onto ``normal`` in angstroms.
    """

    model_config = ConfigDict(extra="forbid")

    normal: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    offsets_angstrom: tuple[FiniteFloat, ...]

    @field_validator("normal")
    @classmethod
    def _validate_unit_normal(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """Require ``normal`` to be a non-zero unit vector.

        Parameters
        ----------
        value : tuple[float, float, float]
            Three-component Cartesian normal vector.

        Returns
        -------
        tuple[float, float, float]
            Validated unit normal vector unchanged.

        Raises
        ------
        ValueError
            If the Euclidean norm of ``value`` is not close to 1.
        """
        norm = math.sqrt(sum(component * component for component in value))
        if not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"normal must be a unit vector with norm 1, got norm {norm:.6g} "
                f"for {value}."
            )
        return value

    @field_validator("offsets_angstrom")
    @classmethod
    def _validate_nonempty_offsets(
        cls, value: tuple[float, ...]
    ) -> tuple[float, ...]:
        """Require at least one detected plane offset.

        Parameters
        ----------
        value : tuple[float, ...]
            Detected plane offsets in angstroms.

        Returns
        -------
        tuple[float, ...]
            Validated non-empty tuple of plane offsets.

        Raises
        ------
        ValueError
            If ``value`` is empty.
        """
        if not value:
            raise ValueError("offsets_angstrom must not be empty.")
        return value
