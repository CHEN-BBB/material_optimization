"""PLA material model with elastic and failure properties."""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ELASTIC_MODULUS, POISSON_RATIO, DENSITY, TENSILE_STRENGTH, COMPRESSIVE_STRENGTH


class PLAMaterial:
    """PLA (Polylactic Acid) material model.

    Properties:
        E: Elastic modulus (MPa)
        nu: Poisson's ratio
        rho: Density (kg/mm³)
        sigma_t: Tensile strength (MPa)
        sigma_c: Compressive strength (MPa)
    """

    def __init__(self):
        self.E = ELASTIC_MODULUS
        self.nu = POISSON_RATIO
        self.rho = DENSITY
        self.sigma_t = TENSILE_STRENGTH
        self.sigma_c = COMPRESSIVE_STRENGTH
        self.G = self.E / (2 * (1 + self.nu))  # Shear modulus

    def stress_strain(self, strain: np.ndarray) -> np.ndarray:
        """Compute stress-strain curve with brittle failure.

        Linear elastic up to failure, then zero stress (brittle fracture).

        Args:
            strain: array of strain values (positive = compression)

        Returns:
            stress: array of stress values (positive = compression, MPa)
        """
        strain = np.asarray(strain, dtype=float)
        stress = self.E * strain
        # Brittle failure at compressive strength
        failed = np.abs(stress) > self.sigma_c
        stress[failed] = 0.0
        return stress

    def max_strain(self) -> float:
        """Maximum strain before failure."""
        return self.sigma_c / self.E

    def cross_section_area(self, diameter: float) -> float:
        """Cross-sectional area of a circular truss element.

        Args:
            diameter: element diameter in mm

        Returns:
            area: cross-sectional area in mm²
        """
        return np.pi * (diameter / 2) ** 2

    def element_mass(self, diameter: float, length: float) -> float:
        """Mass of a single truss element.

        Args:
            diameter: element diameter in mm
            length: element length in mm

        Returns:
            mass: element mass in kg
        """
        volume = self.cross_section_area(diameter) * length  # mm³
        return volume * self.rho  # kg

    def element_stiffness_matrix(self, diameter: float, length: float,
                                  direction: np.ndarray) -> np.ndarray:
        """Local stiffness matrix for a 3D truss element.

        6x6 matrix for 2 nodes with 3 DOF each (axial only).

        Args:
            diameter: element diameter in mm
            length: element length in mm
            direction: unit vector from node 1 to node 2

        Returns:
            K: (6, 6) stiffness matrix
        """
        A = self.cross_section_area(diameter)
        k_axial = self.E * A / length

        # Direction cosines
        cx, cy, cz = direction

        # Transformation matrix T: [cx cy cz 0 0 0; 0 0 0 cx cy cz]
        # K_local = k_axial * [1 -1; -1 1] in axial direction
        # K_global = T^T * K_local * T

        c = np.array([cx, cy, cz])
        # Build 6x6 stiffness matrix
        K = np.zeros((6, 6))
        for i in range(3):
            for j in range(3):
                K[i, j] = k_axial * c[i] * c[j]
                K[i, j + 3] = -k_axial * c[i] * c[j]
                K[i + 3, j] = -k_axial * c[i] * c[j]
                K[i + 3, j + 3] = k_axial * c[i] * c[j]

        return K

    def ansys_material_commands(self) -> str:
        """Generate ANSYS APDL material definition commands."""
        return f"""MP,EX,1,{self.E}
MP,PRXY,1,{self.nu}
MP,DENS,1,{self.rho}"""


# Singleton instance
PLA = PLAMaterial()
