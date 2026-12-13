"""Locate planar vacuum terminations and two-phase chemical interfaces."""

from __future__ import annotations

from itertools import product
from typing import Literal

from ase import Atoms
import numpy as np
from numpy.typing import NDArray

from temper.schemas.planes import FramePlanes
from temper.utils.defaults import (
    DEFAULT_MINIMUM_VACUUM_ANGSTROM,
    DEFAULT_PLANE_CUTOFF_ANGSTROM,
)

_INTERFACE_GRID_SIZE = 64
_INTERFACE_SMOOTHING_SIGMA_FRACTION = 0.07
_MINIMUM_HARMONIC_AMPLITUDE = 1e-8
_HARMONIC_TIE_TOLERANCE = 1e-12
_MINIMUM_PHASE_COVERAGE_FRACTION = 0.15
_MINIMUM_COMPOSITION_CONTRAST = 0.30
_AMBIGUOUS_SCORE_RATIO = 0.95
_MINIMUM_CELL_VOLUME_ANGSTROM3 = 1e-10


def _chemical_boundaries(
    fractional_projection: NDArray[np.float64],
    species_indices: NDArray[np.int64],
) -> tuple[float, NDArray[np.float64]]:
    """Find crossings of the midpoint between two chemical compositions.

    Smooth the local element fractions along a periodic candidate normal on a
    64-point circular grid using a periodic Gaussian kernel with standard
    deviation equal to 7% of the lattice repeat period. Anchor the grid phase
    to the first Fourier harmonic of the elemental indicator profiles so that
    translating the structure shifts the grid and interpolated boundaries by
    the same offset. Identify the two most distinct smoothed compositions by
    total variation distance, project each grid point's composition onto the
    difference vector between those two reference compositions, and linearly
    interpolate the two zero-crossings of the midpoint projection.

    Parameters
    ----------
    fractional_projection : numpy.ndarray
        One-dimensional array of fractional coordinates along the candidate
        plane normal, wrapped into ``[0, 1)``.
    species_indices : numpy.ndarray
        One-dimensional array of contiguous non-negative integer species
        indices corresponding to each atom in ``fractional_projection``.

    Returns
    -------
    float
        Maximum total variation distance (in ``[0, 1]``) between the two most
        distinct smoothed elemental composition profiles, or ``0.0`` when two
        sustained regions with exactly two boundaries cannot be resolved.
    numpy.ndarray
        Sorted one-dimensional array of two interpolated plane offsets in
        fractional units within ``[0, 1)``, or an empty array when unresolved.

    Raises
    ------
    ValueError
        If ``species_indices`` is empty or ``fractional_projection`` and
        ``species_indices`` do not have matching one-dimensional shapes.
    IndexError
        If ``species_indices`` contains negative indices.
    """
    # Anchor the sampling grid to the first Fourier harmonic of the dominant
    # species' centered indicator profile so the grid translates and wraps
    # with the atoms. Breaking near-ties within _HARMONIC_TIE_TOLERANCE by
    # selecting the lowest species index keeps the anchor deterministic when
    # multiple elements have equal harmonic amplitudes.
    indicators = np.eye(int(species_indices.max()) + 1)[species_indices]
    centered = indicators - indicators.mean(axis=0)
    harmonics = np.exp(2j * np.pi * fractional_projection) @ centered
    amplitudes = np.abs(harmonics)
    max_amplitude = float(amplitudes.max())
    if max_amplitude < _MINIMUM_HARMONIC_AMPLITUDE:
        return 0.0, np.empty(0)
    dominant_indices = np.flatnonzero(
        amplitudes >= max_amplitude * (1.0 - _HARMONIC_TIE_TOLERANCE)
    )
    anchor_harmonic = harmonics[int(dominant_indices[0])]
    grid = (
        np.angle(anchor_harmonic) / (2 * np.pi)
        + np.arange(_INTERFACE_GRID_SIZE) / _INTERFACE_GRID_SIZE
    )
    phase_offsets = (grid[:, None] - fractional_projection + 0.5) % 1.0 - 0.5
    weights = np.exp(
        -0.5 * (phase_offsets / _INTERFACE_SMOOTHING_SIGMA_FRACTION) ** 2
    )
    profiles = weights @ indicators / weights.sum(axis=1, keepdims=True)
    distances = np.abs(profiles[:, None] - profiles).sum(axis=2) / 2
    first_peak, second_peak = np.unravel_index(
        int(distances.argmax()), distances.shape
    )
    contrast = float(distances[first_peak, second_peak])
    composition_direction = profiles[first_peak] - profiles[second_peak]
    midpoint_composition = (profiles[first_peak] + profiles[second_peak]) / 2
    signed_projection = (
        profiles - midpoint_composition
    ) @ composition_direction
    next_signed_projection = np.roll(signed_projection, -1)
    crossings = np.flatnonzero(
        (signed_projection >= 0) != (next_signed_projection >= 0)
    )
    if (
        crossings.size != 2
        or min(
            np.mean(signed_projection >= 0),
            np.mean(signed_projection < 0),
        )
        < _MINIMUM_PHASE_COVERAGE_FRACTION
    ):
        return 0.0, np.empty(0)
    interpolation_fractions = signed_projection[crossings] / (
        signed_projection[crossings] - next_signed_projection[crossings]
    )
    wrapped_boundaries = (
        grid[crossings] + interpolation_fractions / _INTERFACE_GRID_SIZE
    ) % 1.0
    wrapped_boundaries[wrapped_boundaries >= 1.0] = 0.0
    boundary_fractions = np.sort(wrapped_boundaries)
    return contrast, boundary_fractions


def detect_planes(
    atoms: Atoms,
    kind: Literal["surface", "interface"],
    *,
    cutoff_angstrom: float = DEFAULT_PLANE_CUTOFF_ANGSTROM,
    minimum_vacuum_angstrom: float = DEFAULT_MINIMUM_VACUUM_ANGSTROM,
) -> tuple[FramePlanes, NDArray[np.bool_]]:
    """Infer parallel planar boundaries and classify atoms by distance to them.

    Search the 13 distinct crystallographic plane orientations whose Miller
    indices ``(h, k, l)`` lie in ``{-1, 0, 1}^3 \\ {(0, 0, 0)}`` (canonicalized
    so the first non-zero index is ``+1``). For each candidate orientation:

    - ``kind="surface"`` requires a single qualifying vacuum gap of width at
      least ``minimum_vacuum_angstrom`` and no second gap at or above that
      threshold. Along a periodic normal, the wraparound gap across the cell
      boundary is included. Along a non-periodic single-axis normal, the empty
      padding inside the cell extent is measured against any interior atomic
      gaps, and the two extreme atomic projections bordering the slab define
      the surface planes.
    - ``kind="interface"`` requires full periodicity along all participating
      cell axes and two chemical composition transitions with total variation
      contrast at least ``0.30`` and at least 15% grid coverage per phase.

    If no candidate orientation qualifies, or if the second-best candidate
    achieves a score within 5% of the best candidate (``score_2 >= 0.95 *
    score_1``), plane detection fails as ambiguous.

    Parameters
    ----------
    atoms : ase.Atoms
        Reference structure with finite atomic positions and a finite,
        full-rank 3D unit cell.
    kind : {"surface", "interface"}
        Planar boundary type to detect: ``"surface"`` for vacuum-separated
        slabs or ``"interface"`` for periodic solid-solid chemical bilayers.
    cutoff_angstrom : float, default DEFAULT_PLANE_CUTOFF_ANGSTROM
        Positive finite inclusive distance threshold from either detected
        plane in angstroms (default 3.0 Å).
    minimum_vacuum_angstrom : float, default DEFAULT_MINIMUM_VACUUM_ANGSTROM
        Positive finite minimum vacuum gap in angstroms required for
        ``kind="surface"`` (default 6.0 Å).

    Returns
    -------
    FramePlanes
        Detected Cartesian unit normal vector and the two signed plane offsets
        from the Cartesian origin in angstroms.
    numpy.ndarray
        One-dimensional boolean array of length ``len(atoms)`` where ``True``
        marks atoms whose shortest distance to either detected plane is at
        most ``cutoff_angstrom``.

    Raises
    ------
    ValueError
        If ``cutoff_angstrom`` or ``minimum_vacuum_angstrom`` is non-positive
        or non-finite, ``atoms`` is empty or has a degenerate cell, ``kind``
        is invalid, no candidate plane orientation qualifies, or two candidate
        orientations have scores within 5% of each other.
    """
    if not np.isfinite(cutoff_angstrom) or cutoff_angstrom <= 0:
        raise ValueError("cutoff_angstrom must be positive and finite.")
    if kind == "surface" and (
        not np.isfinite(minimum_vacuum_angstrom)
        or minimum_vacuum_angstrom <= 0
    ):
        raise ValueError(
            "minimum_vacuum_angstrom must be positive and finite."
        )
    if (
        not len(atoms)
        or not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
        or atoms.cell.rank != 3
        or atoms.cell.volume < _MINIMUM_CELL_VOLUME_ANGSTROM3
    ):
        raise ValueError(
            "Plane detection requires finite positions and a finite full-rank"
            " cell."
        )
    if kind not in ("surface", "interface"):
        raise ValueError(f"Unknown region type {kind!r}.")
    reciprocal = atoms.cell.reciprocal().array
    _, species_indices = np.unique(atoms.numbers, return_inverse=True)
    candidates = []
    # Canonicalize antipodal Miller index pairs (h, k, l) and (-h, -k, -l) by
    # requiring the first non-zero index to be +1, yielding 13 plane families.
    for indices in product((-1, 0, 1), repeat=3):
        if next((index for index in indices if index), 0) != 1:
            continue
        hkl = np.array(indices)
        periodic = bool(np.all(atoms.pbc[hkl != 0]))
        if not periodic and (
            np.count_nonzero(hkl) != 1 or kind == "interface"
        ):
            continue
        reciprocal_vector = hkl @ reciprocal
        period = float(1 / np.linalg.norm(reciprocal_vector))
        normal = reciprocal_vector * period
        projection = atoms.positions @ normal
        fractional_projection = (projection / period) % 1.0
        fractional_projection[fractional_projection >= 1.0] = 0.0
        if kind == "surface":
            if periodic:
                positions = np.sort(fractional_projection * period)
                gaps = np.diff(positions, append=positions[0] + period)
                gap_index = int(gaps.argmax())
                score = float(gaps[gap_index])
                if (
                    score < minimum_vacuum_angstrom
                    or np.count_nonzero(gaps >= minimum_vacuum_angstrom) != 1
                ):
                    continue
                offsets = positions[
                    [gap_index, (gap_index + 1) % len(positions)]
                ]
            else:
                positions = np.sort(projection)
                interior_gaps = np.diff(positions)
                exterior_gap = float(period - (positions[-1] - positions[0]))
                gaps = np.append(interior_gaps, exterior_gap)
                if (
                    exterior_gap < minimum_vacuum_angstrom
                    or np.count_nonzero(gaps >= minimum_vacuum_angstrom) != 1
                ):
                    continue
                score = exterior_gap
                offsets = positions[[len(positions) - 1, 0]]
        else:
            score, offsets = _chemical_boundaries(
                fractional_projection, species_indices
            )
            if score < _MINIMUM_COMPOSITION_CONTRAST:
                continue
            offsets = offsets * period
        candidates.append((score, normal, period, periodic, offsets))

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if not candidates or (
        len(candidates) > 1
        and candidates[1][0] >= _AMBIGUOUS_SCORE_RATIO * candidates[0][0]
    ):
        raise ValueError(f"No unambiguous planar {kind} detected.")
    _, normal, period, periodic, offsets = candidates[0]
    distance = (atoms.positions @ normal)[:, None] - offsets
    if periodic:
        distance -= period * np.rint(distance / period)
    is_near_plane = np.min(np.abs(distance), axis=1) <= cutoff_angstrom
    return (
        FramePlanes(normal=tuple(normal), offsets_angstrom=tuple(offsets)),
        is_near_plane,
    )
