"""Finite Element Analysis for lattice compression.

Supports:
1. PyMAPDL (ANSYS) for high-fidelity simulation
2. Python fallback using scipy for basic truss analysis
"""

import numpy as np
from typing import Any, Optional
from scipy.sparse import lil_matrix, csr_matrix, eye as speye
from scipy.sparse.linalg import spsolve
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (RVE_SIZE, TRUSS_DIAMETER, COMPRESSION_SPEED,
                    MAX_DISPLACEMENT, N_SUBSTEPS, COMPRESSIVE_STRENGTH, DENSITY)
from data.rve import VERTICES, ELEMENTS, N_ELEMENTS, ELEMENT_LENGTHS, N_VERTICES
from simulation.material import PLA


def clean_force_displacement(force_disp: list,
                              n_sigma: float = 6.0,
                              window: int = 6,
                              min_points: int = 4) -> list:
    """Remove non-physical spikes from a force-displacement curve.

    ANSYS convergence failures produce random force jumps (10x-100x).
    Uses a rolling z-score outlier test: a point is flagged if it deviates
    more than n_sigma standard deviations from the rolling mean.  The
    curve is truncated at the first spike — everything after an unstable
    point is discarded.

    Args:
        force_disp: list of (displacement, force) tuples
        n_sigma: z-score threshold for spike detection
        window: number of prior points for rolling statistics
        min_points: minimum points before spike detection activates

    Returns:
        cleaned: list of (displacement, force) tuples with spikes removed
    """
    if len(force_disp) <= 2:
        return force_disp

    cleaned = [force_disp[0]]

    for i in range(1, len(force_disp)):
        disp, force = force_disp[i]

        # Not enough history yet — accept unconditionally
        if len(cleaned) < min_points:
            cleaned.append((disp, force))
            continue

        # Rolling statistics of last `window` valid points
        start = max(0, len(cleaned) - window)
        recent = [f for _, f in cleaned[start:]]
        mean_f = sum(recent) / len(recent)
        std_f = (sum((x - mean_f) ** 2 for x in recent) / len(recent)) ** 0.5

        # Spike detection: z-score exceeds threshold
        if std_f > 1.0:
            z = abs(force - mean_f) / std_f
            if z > n_sigma:
                break
        else:
            # Very low variance — use ratio check as fallback
            if mean_f > 1.0 and force > mean_f * 8.0:
                break

        # Detect sudden drops to near-zero (element death artifacts)
        if mean_f > 100.0 and force < mean_f * 0.05:
            break

        cleaned.append((disp, force))

    return cleaned


def compute_compressive_strength_from_curve(force_disp: list,
                                            face_area: float) -> float:
    """Compute macroscopic compressive strength from a cleaned F-D curve.

    Args:
        force_disp: cleaned list of (displacement, force) tuples
        face_area: RVE face area in mm²

    Returns:
        strength: compressive strength in MPa (N/mm²)
    """
    if not force_disp:
        return 0.0
    peak_force = max(f for _, f in force_disp)
    return peak_force / face_area


class PythonTrussFEA:
    """Simplified truss FEA using direct stiffness method (Python/scipy).

    Implements nonlinear incremental loading with stress-based failure detection.
    """

    def __init__(self, truss_diameter: float = TRUSS_DIAMETER):
        self.d = truss_diameter
        self.A = PLA.cross_section_area(truss_diameter)
        self.n_dof = N_VERTICES * 3  # 3 DOF per node (x, y, z)

    def assemble_stiffness(self, active_elements: set,
                           damage: dict = None) -> csr_matrix:
        """Assemble global stiffness matrix for active elements.

        Args:
            active_elements: set of 1-based element IDs
            damage: optional dict mapping element_id -> damage factor [0,1]
                    0 = undamaged, 1 = fully failed (skipped)

        Returns:
            K: (n_dof, n_dof) sparse global stiffness matrix
        """
        K = lil_matrix((self.n_dof, self.n_dof))
        if damage is None:
            damage = {}

        for eid in active_elements:
            d = damage.get(eid, 0.0)
            if d >= 1.0:
                continue  # fully failed, skip

            idx = eid - 1
            v1, v2 = ELEMENTS[idx]
            length = ELEMENT_LENGTHS[idx]
            direction = VERTICES[v2] - VERTICES[v1]
            direction = direction / np.linalg.norm(direction)

            k_local = PLA.element_stiffness_matrix(self.d, length, direction)
            k_local *= (1.0 - d)  # degrade stiffness

            dofs = [3 * v1, 3 * v1 + 1, 3 * v1 + 2,
                    3 * v2, 3 * v2 + 1, 3 * v2 + 2]

            for i in range(6):
                for j in range(6):
                    K[dofs[i], dofs[j]] += k_local[i, j]

        return csr_matrix(K)

    def get_boundary_conditions(self) -> tuple:
        """Define boundary conditions for compression test.

        Bottom face (z=0): fixed in all DOFs
        Top face (z=RVE_SIZE): prescribed z-displacement

        Returns:
            fixed_dofs: list of fixed DOF indices
            loaded_dofs: list of loaded DOF indices (z-direction on top face)
        """
        fixed_dofs = []
        loaded_dofs = []

        for idx in range(N_VERTICES):
            z = VERTICES[idx, 2]
            if np.isclose(z, 0.0):
                # Bottom face: fix all DOFs
                fixed_dofs.extend([3 * idx, 3 * idx + 1, 3 * idx + 2])
            elif np.isclose(z, RVE_SIZE):
                # Top face: only z-DOF is loaded
                loaded_dofs.append(3 * idx + 2)

        return fixed_dofs, loaded_dofs

    def compute_element_stress(self, active_elements: set,
                                displacement: np.ndarray) -> np.ndarray:
        """Compute axial stress in each active element.

        Args:
            active_elements: set of 1-based element IDs
            displacement: (n_dof,) nodal displacement vector

        Returns:
            stresses: dict mapping element_id -> axial stress (MPa)
        """
        stresses = {}
        for eid in active_elements:
            idx = eid - 1
            v1, v2 = ELEMENTS[idx]
            length = ELEMENT_LENGTHS[idx]
            direction = VERTICES[v2] - VERTICES[v1]
            direction = direction / np.linalg.norm(direction)

            # Element displacement
            u1 = displacement[3 * v1: 3 * v1 + 3]
            u2 = displacement[3 * v2: 3 * v2 + 3]

            # Axial strain = (u2 - u1) . direction / length
            axial_strain = np.dot(u2 - u1, direction) / length
            axial_stress = PLA.E * axial_strain

            stresses[eid] = axial_stress

        return stresses

    def _euler_buckling_force(self, length: float) -> float:
        """Euler critical buckling force for a pinned-pinned circular truss.

        P_cr = pi^2 * E * I / L^2

        Args:
            length: element length in mm

        Returns:
            P_cr: critical buckling force in N
        """
        I = np.pi * self.d**4 / 64.0  # second moment of area, mm^4
        return np.pi**2 * PLA.E * I / length**2

    def run_compression(self, active_elements: set,
                         n_substeps: int = N_SUBSTEPS) -> dict:
        """Run incremental compression with progressive damage + buckling.

        Failure modes:
        1. Material: stress >= COMPRESSIVE_STRENGTH → damage accumulates
           (stiffness degrades by 0.1 per step; element removed at damage=1.0)
        2. Buckling: |axial_force| >= P_cr (Euler) → element removed immediately

        Compressive strength is taken at the first peak (before first drop).
        Collapse detected when force drops below 60% of first peak.
        Simulation also stops on non-physical force spikes (>3x previous).

        Args:
            active_elements: set of 1-based element IDs
            n_substeps: number of loading increments

        Returns:
            result: dict with mass, compressive_strength, force_displacement, etc.
        """
        if not active_elements:
            return {
                'mass': 0.0, 'compressive_strength': 0.0,
                'max_element_stress': 0.0,
                'max_displacement': 0.0, 'force_displacement': [],
                'collapsed': True, 'collapse_step': 0
            }

        # Pre-compute Euler buckling force for each element
        P_cr = {}
        for eid in active_elements:
            length = ELEMENT_LENGTHS[eid - 1]
            P_cr[eid] = self._euler_buckling_force(length)

        total_mass = sum(
            PLA.element_mass(self.d, ELEMENT_LENGTHS[eid - 1])
            for eid in active_elements
        )

        fixed_dofs, loaded_dofs = self.get_boundary_conditions()

        all_dofs = set(range(self.n_dof))
        fixed_set = set(fixed_dofs)
        prescribed_set = set(loaded_dofs)
        free_set = all_dofs - fixed_set - prescribed_set

        free_dofs = sorted(free_set)
        prescribed_dofs = sorted(prescribed_set)

        if len(free_dofs) == 0 or len(prescribed_dofs) == 0:
            return {
                'mass': total_mass, 'compressive_strength': 0.0,
                'max_element_stress': 0.0,
                'max_displacement': 0.0, 'force_displacement': [],
                'collapsed': True, 'collapse_step': 0
            }

        f_idx = np.array(free_dofs)
        p_idx = np.array(prescribed_dofs)

        # --- Progressive damage + buckling solver ---
        delta_u = MAX_DISPLACEMENT / n_substeps
        u_full = np.zeros(self.n_dof)
        force_disp = []
        max_stress = 0.0
        damage = {}                       # element_id -> damage [0, 1]
        A = PLA.cross_section_area(self.d)  # mm^2

        first_peak_force = 0.0
        first_peak_step = 0
        prev_force = 0.0
        force_dropped = False
        collapse_step = n_substeps
        collapse_ratio = 0.6
        peak_window = 5           # look-ahead steps for local maximum
        smooth_window = 3         # rolling average for noise filtering
        recent_forces = []        # force history for smoothing and peak detection

        def _build_submatrices():
            K = self.assemble_stiffness(active_elements, damage)
            Kff = K[np.ix_(f_idx, f_idx)]
            Kfp = K[np.ix_(f_idx, p_idx)]
            Kpf = K[np.ix_(p_idx, f_idx)]
            Kpp = K[np.ix_(p_idx, p_idx)]
            reg = 1e-8 * speye(Kff.shape[0], format='csr')
            return Kff + reg, Kfp, Kpf, Kpp

        K_ff, K_fp, K_pf, K_pp = _build_submatrices()

        for step in range(1, n_substeps + 1):
            du_p = np.full(len(p_idx), -delta_u)
            rhs_f = -K_fp.dot(du_p)

            try:
                du_f = spsolve(K_ff, rhs_f)
                if np.any(np.isnan(du_f)) or np.any(np.isinf(du_f)):
                    break
            except Exception:
                break

            u_full[f_idx] += du_f
            u_full[p_idx] += du_p

            reaction_vec = K_pf.dot(u_full[f_idx]) + K_pp.dot(u_full[p_idx])
            reaction_force = abs(np.sum(reaction_vec))

            if step == 1 and reaction_force < 1e-6:
                break

            # Check element failure: damage + buckling
            stresses = self.compute_element_stress(active_elements, u_full)
            new_damage = False
            for eid, stress in stresses.items():
                abs_stress = abs(stress)
                if abs_stress > max_stress:
                    max_stress = abs_stress

                # Buckling: immediate removal
                axial_force = abs_stress * A
                if axial_force >= P_cr.get(eid, 1e10):
                    damage[eid] = 1.0
                    new_damage = True
                    continue

                # Material damage: gradual degradation (scaled by step size)
                if abs_stress >= COMPRESSIVE_STRENGTH:
                    old_d = damage.get(eid, 0.0)
                    delta_d = 0.1 * (N_SUBSTEPS / n_substeps)
                    new_d = min(1.0, old_d + delta_d)
                    if new_d > old_d + 1e-6:
                        damage[eid] = new_d
                        new_damage = True

            force_disp.append((step * delta_u, reaction_force))

            # Track force history for smoothing
            recent_forces.append(reaction_force)
            if len(recent_forces) > peak_window + smooth_window:
                recent_forces.pop(0)

            # Smoothed force for peak detection (reduces numerical noise)
            if len(recent_forces) >= smooth_window:
                f_smooth = np.mean(recent_forces[-smooth_window:])
            else:
                f_smooth = reaction_force

            # Detect first peak via local maximum (sliding window)
            if not force_dropped:
                if len(recent_forces) >= peak_window + 1:
                    # Current smoothed force < max of previous peak_window steps
                    recent_smooth = [np.mean(recent_forces[max(0,j-smooth_window+1):j+1])
                                     for j in range(len(recent_forces)-1)]
                    local_max = max(recent_smooth[-peak_window:]) if recent_smooth else 0.0
                    if f_smooth < local_max * 0.995:  # 0.5% drop from local max
                        force_dropped = True
                        first_peak_force = local_max
                        first_peak_step = step - peak_window
                elif f_smooth > first_peak_force:
                    first_peak_force = f_smooth
                    first_peak_step = step

            prev_force = reaction_force

            # Rebuild stiffness if damage changed
            if new_damage:
                K_ff, K_fp, K_pf, K_pp = _build_submatrices()

            # Post-peak collapse check
            if force_dropped and first_peak_force > 0:
                if reaction_force < first_peak_force * collapse_ratio:
                    collapse_step = first_peak_step
                    break

            # Stop on non-physical force spike (numerical instability)
            if len(force_disp) >= 5:
                recent = [f for _, f in force_disp[-6:-1]]
                mean_f = np.mean(recent)
                std_f = np.std(recent)
                if std_f > 1.0:
                    z = abs(reaction_force - mean_f) / std_f
                    if z > 6.0:
                        force_disp.pop()
                        break
                elif mean_f > 1.0 and reaction_force > mean_f * 8.0:
                    force_disp.pop()
                    break
                if mean_f > 100.0 and reaction_force < mean_f * 0.05:
                    force_disp.pop()
                    break

        collapsed = collapse_step < n_substeps

        # Macroscopic compressive stress = first-peak force / specimen face area
        face_area = RVE_SIZE * RVE_SIZE  # mm^2
        macro_strength = first_peak_force / face_area  # N/mm^2 = MPa

        return {
            'mass': total_mass,
            'compressive_strength': macro_strength,
            'max_element_stress': max_stress,
            'max_displacement': collapse_step * delta_u if collapsed else MAX_DISPLACEMENT,
            'force_displacement': force_disp,
            'collapsed': collapsed,
            'collapse_step': collapse_step
        }


class PyMAPDLFEA:
    """ANSYS FEA via PyMAPDL for high-fidelity simulation.

    Requires ansys-mapdl-core package and ANSYS installation.
    Properly manages processor context: PREP7 -> SOLUTION -> POST1.
    """

    def __init__(self, truss_diameter: float = TRUSS_DIAMETER, port: int = 50053):
        self.d = truss_diameter
        self.mapdl: Any = None  # assigned to Mapdl instance after start()
        self.port = port  # use non-default port to avoid conflicts

    def start(self):
        """Launch MAPDL instance."""
        try:
            from ansys.mapdl.core import launch_mapdl
            self.mapdl = launch_mapdl(port=self.port, override=True,
                                       loglevel="ERROR")
            self.mapdl.ignore_errors = True
            return True
        except Exception as e:
            print(f"PyMAPDL launch failed: {e}")
            return False

    def _setup_material(self):
        """Define PLA material in ANSYS. Must be called in PREP7."""
        self.mapdl.prep7()
        self.mapdl.mp("EX", 1, PLA.E)
        self.mapdl.mp("PRXY", 1, PLA.nu)
        self.mapdl.mp("DENS", 1, PLA.rho)

        # BEAM188 element type
        self.mapdl.et(1, "BEAM188")
        # Circular cross-section
        self.mapdl.sectype(1, "BEAM", "CSOLID")
        self.mapdl.secdata(self.d / 2)  # radius

    def build_model(self, active_elements: set):
        """Build lattice model in ANSYS. Runs in PREP7.

        Only creates keypoints for vertices actually used by elements,
        avoiding free-floating nodes that cause singular stiffness matrix.
        """
        self.mapdl.prep7()

        # Find used vertices
        used_vertices = set()
        for eid in active_elements:
            v1, v2 = ELEMENTS[eid - 1]
            used_vertices.add(v1)
            used_vertices.add(v2)

        # Create keypoints only for used vertices, with remapped IDs
        self._vertex_map = {}  # old_vertex_idx -> new_keypoint_id
        for new_id, old_id in enumerate(sorted(used_vertices)):
            x, y, z = VERTICES[old_id]
            self.mapdl.k(new_id + 1, x, y, z)
            self._vertex_map[old_id] = new_id + 1

        # Create lines using remapped keypoint IDs
        for eid in active_elements:
            v1, v2 = ELEMENTS[eid - 1]
            self.mapdl.l(self._vertex_map[v1], self._vertex_map[v2])

        # Mesh all lines with 3 elements per member for buckling accuracy
        self.mapdl.lesize("ALL", ndiv=3)
        self.mapdl.lmesh("ALL")

    def apply_bc_and_load(self):
        """Apply boundary conditions: fix bottom, constrain top lateral DOFs.
        Must be called in PREP7 before entering SOLUTION.
        """
        self.mapdl.prep7()

        # Select bottom face nodes (z=0) - fix all DOFs including rotations
        self.mapdl.nsel("S", "LOC", "Z", 0)
        self.mapdl.d("ALL", "UX", 0)
        self.mapdl.d("ALL", "UY", 0)
        self.mapdl.d("ALL", "UZ", 0)
        self.mapdl.d("ALL", "ROTX", 0)
        self.mapdl.d("ALL", "ROTY", 0)
        self.mapdl.d("ALL", "ROTZ", 0)

        # Select top face nodes (z=RVE_SIZE) - constrain lateral, free in Z
        self.mapdl.nsel("S", "LOC", "Z", RVE_SIZE)
        self.mapdl.d("ALL", "UX", 0)
        self.mapdl.d("ALL", "UY", 0)
        self.mapdl.d("ALL", "ROTX", 0)
        self.mapdl.d("ALL", "ROTY", 0)

        self.mapdl.allsel()

    def _run_buckling_analysis(self) -> float:
        """Run linear buckling analysis to find critical displacement.

        Applies a unit reference displacement (-1 mm) on the top face,
        solves for prestress, then extracts the first buckling eigenvalue.
        Critical displacement = eigenvalue * 1 mm.

        Returns:
            u_cr: critical displacement in mm (0.0 if analysis fails)
        """
        try:
            # --- Prestress static solve ---
            self.mapdl.slashsolu()
            self.mapdl.antype("STATIC")
            self.mapdl.pstress("ON")

            # Apply unit reference displacement
            self.mapdl.nsel("S", "LOC", "Z", RVE_SIZE)
            self.mapdl.d("ALL", "UZ", -1.0)
            self.mapdl.allsel()

            self.mapdl.outres("ALL", "ALL")
            self.mapdl.solve()

            # --- Buckling solve ---
            self.mapdl.slashsolu()
            self.mapdl.antype("BUCKL")
            self.mapdl.bucopt("LANB", 1)  # 1 mode, Block Lanczos
            self.mapdl.mxpand(1)
            self.mapdl.solve()

            # --- POST1: extract eigenvalue ---
            self.mapdl.post1()
            self.mapdl.set(1, 1)

            # Eigenvalue is the load multiplier
            eigenvalue = self.mapdl.get("LAMBDA", "ACTIVE", 0, "SET", "FREQ")
            u_cr = abs(float(eigenvalue))

            self.mapdl.allsel()
            return u_cr
        except Exception:
            self.mapdl.allsel()
            return 0.0

    def solve_incremental(self, active_elements: set,
                           n_substeps: int = N_SUBSTEPS) -> dict:
        """Run incremental compression with element death + buckling in ANSYS.

        1. Linear buckling analysis (BUCKL) to find critical displacement
        2. Incremental static solve with NLGEOM for geometric nonlinearity
        3. Element death (EKILL) when stress >= COMPRESSIVE_STRENGTH

        Compressive strength is taken at the first peak (before first drop).
        Collapse detected when force drops below 60% of first peak.
        """
        total_mass = sum(
            PLA.element_mass(self.d, ELEMENT_LENGTHS[eid - 1])
            for eid in active_elements
        )

        # --- Step 1: Linear buckling analysis ---
        u_cr = self._run_buckling_analysis()

        # --- Step 2: Incremental static solve with element death ---
        delta_u = MAX_DISPLACEMENT / n_substeps
        max_stress = 0.0
        first_peak_force = 0.0
        first_peak_step = 0
        prev_force = 0.0
        force_dropped = False
        collapse_step = n_substeps
        collapse_ratio = 0.6
        peak_window = 5
        smooth_window = 3
        recent_forces = []
        force_disp = []

        # Global solver settings (set once before the loop)
        self.mapdl.slashsolu()
        self.mapdl.antype("STATIC")
        self.mapdl.nlgeom("ON")
        self.mapdl.autots("ON")                   # Adaptive time stepping
        self.mapdl.neqit(50)                       # Max equilibrium iterations
        self.mapdl.cnvtol("F", 1, 0.005, 0)       # Force convergence 0.5%
        self.mapdl.lnsrch("ON")                    # Line search
        self.mapdl.pred("ON")                      # Predictor
        self.mapdl.ncnv("STOP")                    # Stop on non-convergence
        self.mapdl.outres("ALL", "LAST")           # Write only last substep
        self.mapdl.stabilize("ENERGY", "CONSTANT", 0.001)  # Post-buckling stabilization

        for step in range(1, n_substeps + 1):
            disp = step * delta_u

            # --- SOLUTION processor ---
            self.mapdl.slashsolu()
            self.mapdl.antype("STATIC")
            self.mapdl.nlgeom("ON")

            # Apply incremental displacement on top face (Z direction)
            self.mapdl.nsel("S", "LOC", "Z", RVE_SIZE)
            self.mapdl.d("ALL", "UZ", -disp)
            self.mapdl.allsel()

            # Adaptive substep control — finer near buckling point
            if u_cr > 0 and abs(disp - u_cr) < u_cr * 0.2:
                self.mapdl.nsubst(20, 200, 10)     # Very fine near buckling
            else:
                self.mapdl.nsubst(10, 100, 5)      # Standard fine stepping

            # Solve — ignore_errors is True so we must check convergence manually
            self.mapdl.solve()

            # --- POST1 processor: check if solve converged ---
            try:
                self.mapdl.post1()
                self.mapdl.set("LAST")
            except Exception:
                break  # No valid result set — solver failed, stop

            # Extract max stress and kill overloaded elements immediately
            step_max_stress = self._extract_beam_max_stress()
            max_stress = max(max_stress, step_max_stress)

            if step_max_stress >= COMPRESSIVE_STRENGTH:
                self._kill_overloaded_elements()

            # Get reaction force via FSUM
            reaction_force = self._extract_reaction_force_z()
            force_disp.append((disp, reaction_force))

            # Spike detection: stop simulation on non-physical force jumps
            if len(force_disp) >= 5:
                recent = [f for _, f in force_disp[-7:-1]]
                mean_f = sum(recent) / len(recent)
                std_f = (sum((x - mean_f)**2 for x in recent) / len(recent))**0.5
                is_spike = False
                if std_f > 1.0:
                    z = abs(reaction_force - mean_f) / std_f
                    if z > 6.0:
                        is_spike = True
                elif mean_f > 1.0 and reaction_force > mean_f * 8.0:
                    is_spike = True
                if mean_f > 100.0 and reaction_force < mean_f * 0.05:
                    is_spike = True
                if is_spike:
                    force_disp.pop()
                    break

            # Track force history for smoothing
            recent_forces.append(reaction_force)
            if len(recent_forces) > peak_window + smooth_window:
                recent_forces.pop(0)

            # Smoothed force for peak detection
            if len(recent_forces) >= smooth_window:
                f_smooth = np.mean(recent_forces[-smooth_window:])
            else:
                f_smooth = reaction_force

            # Detect first peak via local maximum (sliding window)
            if not force_dropped:
                if len(recent_forces) >= peak_window + 1:
                    recent_smooth = [np.mean(recent_forces[max(0,j-smooth_window+1):j+1])
                                     for j in range(len(recent_forces)-1)]
                    local_max = max(recent_smooth[-peak_window:]) if recent_smooth else 0.0
                    if f_smooth < local_max * 0.995:
                        force_dropped = True
                        first_peak_force = local_max
                        first_peak_step = step - peak_window
                elif f_smooth > first_peak_force:
                    first_peak_force = f_smooth
                    first_peak_step = step

            prev_force = reaction_force

            # Post-peak collapse check: force dropped below 60% of first peak
            if force_dropped and first_peak_force > 0:
                if reaction_force < first_peak_force * collapse_ratio:
                    collapse_step = first_peak_step
                    break

        collapsed = collapse_step < n_substeps

        # Macroscopic compressive stress = first-peak force / specimen face area
        face_area = RVE_SIZE * RVE_SIZE  # mm^2
        macro_strength = first_peak_force / face_area  # N/mm^2 = MPa

        return {
            'mass': total_mass,
            'compressive_strength': macro_strength,
            'max_element_stress': max_stress,
            'max_displacement': collapse_step * delta_u if collapsed else MAX_DISPLACEMENT,
            'force_displacement': force_disp,
            'collapsed': collapsed,
            'collapse_step': collapse_step
        }

    def _kill_overloaded_elements(self) -> int:
        """Kill elements whose stress exceeds COMPRESSIVE_STRENGTH.

        Must be called in POST1 after a solve.  Returns count of newly killed elements.
        Uses ETABLE + ESEL to batch-select overloaded elements, then EKILL them.
        """
        try:
            self.mapdl.post1()
            self.mapdl.set("LAST")

            # Build element table with absolute axial stress
            # For BEAM188, NMISC,1 contains max absolute stress
            self.mapdl.etable("SMAX", "NMISC", 1)

            # Select alive elements above stress threshold
            self.mapdl.esel("S", "LIVE")
            self.mapdl.esel("R", "ETAB", "SMAX", COMPRESSIVE_STRENGTH, 1e10)

            # Count selected elements
            try:
                n_kill = int(self.mapdl.get("NSEL", "ELEM", 0, "COUNT"))
            except Exception:
                n_kill = 0

            if n_kill > 0:
                # Kill them in SOLUTION context
                self.mapdl.slashsolu()
                self.mapdl.ekill("ALL")

            self.mapdl.allsel()
            return n_kill
        except Exception:
            self.mapdl.allsel()
            return 0

    def _extract_beam_max_stress(self) -> float:
        """Extract max absolute axial stress (SXX) from BEAM188 elements.

        Uses the result object's nodal_stress which returns (n_nodes, 6):
        [SX, SY, SZ, SXY, SYZ, SXZ].  For beams, SX is the axial stress.
        """
        try:
            result = self.mapdl.result
            rnum = max(0, result.nsets - 1)
            _, stress = result.nodal_stress(rnum)
            if stress is not None and len(stress) > 0:
                # Column 0 = SXX (axial stress along beam axis)
                axial = stress[:, 0]
                return float(np.max(np.abs(axial)))
        except Exception:
            pass
        return 0.0

    def _extract_reaction_force_z(self) -> float:
        """Extract total Z reaction force on top face via result.nodal_reaction_forces.

        Returns: (values, node_ids, dof_ids)
            values: 1D array of force magnitudes
            node_ids: 1D array of node numbers
            dof_ids: 1D array of DOF indices (3 = UZ)
        """
        try:
            result = self.mapdl.result
            # Use last result set (index = nsets - 1)
            rnum = max(0, result.nsets - 1)
            values, node_ids, dof_ids = result.nodal_reaction_forces(rnum)
            if values is None or len(values) == 0:
                return 0.0
            # Build set of top-face node numbers
            all_nodes = self.mapdl.mesh.nodes
            top_mask = np.abs(all_nodes[:, 2] - RVE_SIZE) < 0.1
            if not np.any(top_mask):
                return 0.0
            top_nnum = set(self.mapdl.mesh.nnum[top_mask])
            # Sum FZ for top-face nodes (DOF=3 is UZ), then take absolute
            fz_sum = 0.0
            for j in range(len(values)):
                if dof_ids[j] == 3 and node_ids[j] in top_nnum:
                    fz_sum += values[j]  # keep sign: negative = compression
            return abs(float(fz_sum))
        except Exception:
            return 0.0

    def cleanup(self):
        """Close MAPDL instance."""
        if self.mapdl is not None:
            try:
                self.mapdl.exit()
            except Exception:
                pass


def run_fea(active_elements: set, use_ansys: bool = False,
            truss_diameter: float = TRUSS_DIAMETER,
            port: int = 50053) -> dict:
    """Run FEA simulation on a lattice unit cell.

    Args:
        active_elements: set of 1-based element IDs
        use_ansys: if True, try PyMAPDL first, fall back to Python
        truss_diameter: truss element diameter in mm
        port: MAPDL port number (use different ports for parallel runs)

    Returns:
        result: dict with mass, compressive_strength, etc.
    """
    if use_ansys:
        solver = PyMAPDLFEA(truss_diameter, port=port)
        try:
            if solver.start():
                solver._setup_material()
                solver.build_model(active_elements)
                solver.apply_bc_and_load()
                result = solver.solve_incremental(active_elements)
                solver.cleanup()
                return result
            else:
                print("  MAPDL launch failed, falling back to Python FEA")
        except Exception as e:
            print(f"  PyMAPDL error: {e}, falling back to Python FEA")
            solver.cleanup()

    solver = PythonTrussFEA(truss_diameter)
    return solver.run_compression(active_elements)


def _run_fea_worker(args: tuple) -> dict:
    """Top-level worker function for ProcessPoolExecutor (must be picklable)."""
    active_elements, use_ansys, truss_diameter, port = args
    return run_fea(active_elements, use_ansys, truss_diameter, port=port)


def run_fea_batch(active_elements_list: list,
                  use_ansys: bool = False,
                  truss_diameter: float = TRUSS_DIAMETER,
                  n_workers: Optional[int] = None,
                  verbose: bool = True) -> list:
    """Run FEA on multiple lattice designs in parallel.

    Args:
        active_elements_list: list of sets, each containing 1-based element IDs
        use_ansys: if True, try PyMAPDL for each design
        truss_diameter: truss element diameter in mm
        n_workers: number of parallel workers (default: os.cpu_count())
        verbose: print progress

    Returns:
        results: list of result dicts in the same order as input
    """
    n = len(active_elements_list)
    if n == 0:
        return []

    # ANSYS cannot run multiple MAPDL instances in parallel (license/resource limits)
    if use_ansys:
        n_workers = 1

    if n_workers is None:
        n_workers = min(os.cpu_count() or 4, n)

    if n_workers <= 1:
        return [_run_fea_worker((ae, use_ansys, truss_diameter, 50053))
                for ae in active_elements_list]

    results = [None] * n

    try:
        from tqdm import tqdm
        pbar = tqdm(total=n, desc="Parallel FEA", unit="sample",
                    disable=not verbose)
    except ImportError:
        pbar = None
        if verbose:
            print(f"  Running {n} FEA simulations with {n_workers} workers...")

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_to_idx = {
            pool.submit(_run_fea_worker,
                        (ae, use_ansys, truss_diameter, 50053 + i)): i
            for i, ae in enumerate(active_elements_list)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    return results


if __name__ == "__main__":
    from data.fingerprint import random_fingerprint, decode_fingerprint

    # Test with a random structure
    fp = random_fingerprint((10, 30))
    active = decode_fingerprint(fp)
    print(f"Testing FEA with {len(active)} elements...")

    result = run_fea(active, use_ansys=False)
    print(f"Mass: {result['mass']:.6f} kg")
    print(f"Compressive strength: {result['compressive_strength']:.2f} MPa")
    print(f"Collapsed: {result['collapsed']} at step {result['collapse_step']}")
