"""Compression test runner for lattice unit cells."""

import numpy as np
from typing import Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRUSS_DIAMETER
from simulation.fea import run_fea, run_fea_batch
from data.fingerprint import decode_fingerprint


def run_compression_test(fingerprint: np.ndarray,
                          use_ansys: bool = False,
                          truss_diameter: float = TRUSS_DIAMETER) -> dict:
    """Run compression test on a lattice defined by its fingerprint.

    Args:
        fingerprint: (N_ELEMENTS,) binary array
        use_ansys: use ANSYS if available
        truss_diameter: truss diameter in mm

    Returns:
        result: dict with 'mass' (kg), 'compressive_strength' (MPa),
                'force_displacement' curve, 'source' (str), etc.
    """
    active_elements = decode_fingerprint(fingerprint)
    result = run_fea(active_elements, use_ansys, truss_diameter)
    result['source'] = 'ANSYS' if use_ansys else 'Python_FEA'
    return result


def batch_compression(fingerprints: np.ndarray,
                       use_ansys: bool = False,
                       truss_diameter: float = TRUSS_DIAMETER,
                       n_workers: Optional[int] = None,
                       verbose: bool = True) -> tuple:
    """Run compression tests on multiple lattice configurations in parallel.

    Args:
        fingerprints: (n_samples, N_ELEMENTS) binary array
        use_ansys: use ANSYS if available
        truss_diameter: truss diameter in mm
        n_workers: number of parallel workers (default: os.cpu_count())
        verbose: print progress

    Returns:
        masses: (n_samples,) array of masses in kg
        strengths: (n_samples,) array of compressive strengths in MPa
        sources: list of str ('ANSYS' or 'Python_FEA')
        all_results: list of full result dicts (includes force_displacement)
    """
    n_samples = len(fingerprints)
    active_list = [decode_fingerprint(fp) for fp in fingerprints]

    all_results = run_fea_batch(active_list, use_ansys, truss_diameter,
                                n_workers=n_workers, verbose=verbose)

    masses = np.array([r['mass'] for r in all_results])
    strengths = np.array([r['compressive_strength'] for r in all_results])
    sources = ['ANSYS' if use_ansys else 'Python_FEA'] * n_samples

    return masses, strengths, sources, all_results
