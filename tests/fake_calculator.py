"""A small ASE calculator for tests that run without model software."""

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes


class FakeCalculator(Calculator):
    """Return predictable energies, forces and stresses for frames of any size.

    Attributes
    ----------
    implemented_properties : list[str]
        ASE properties provided for each input structure.
    results : dict[str, float | np.ndarray]
        Measurements for the most recently evaluated structure.
    """

    implemented_properties: list[str] = ["energy", "forces", "stress"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy", "forces", "stress"),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        """Use the number of atoms as the energy and each force component.

        Parameters
        ----------
        atoms : Atoms or None, optional
            Structure passed by ASE. A structure is required for this test.
        properties : Sequence[str], optional
            Requested labels. The test calculator computes all three.
        system_changes : Sequence[str], optional
            Changes reported by ASE since the previous calculation.

        Raises
        ------
        AssertionError
            If the test calls the calculator without a structure.
        """
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        count = len(atoms)
        self.results = {
            "energy": float(count),
            "forces": np.full((count, 3), float(count)),
            # Distinct values expose any mix-up of xx, yy, zz, yz, xz, xy.
            "stress": np.arange(6, dtype=float),
        }
