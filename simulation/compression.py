"""Compression test runner for lattice unit cells."""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRUSS_DIAMETER
from simulation.fea import run_fea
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
                       verbose: bool = True) -> tuple:
    """Run compression tests on multiple lattice configurations.

    Args:
        fingerprints: (n_samples, N_ELEMENTS) binary array
        use_ansys: use ANSYS if available
        truss_diameter: truss diameter in mm
        verbose: print progress

    Returns:
        masses: (n_samples,) array of masses in kg
        strengths: (n_samples,) array of compressive strengths in MPa
        sources: list of str ('ANSYS' or 'Python_FEA')
        all_results: list of full result dicts (includes force_displacement)
    """
    try:
        from tqdm import tqdm
        iterator = tqdm(range(len(fingerprints)),
                        desc="FEA simulations", unit="sample",
                        disable=not verbose)
    except ImportError:
        iterator = range(len(fingerprints))
        if verbose:
            print("  (install tqdm for progress bar: pip install tqdm)")

    n_samples = len(fingerprints)
    masses = np.zeros(n_samples)
    strengths = np.zeros(n_samples)
    sources = []
    all_results = []

    for i in iterator:
        result = run_compression_test(fingerprints[i], use_ansys, truss_diameter)
        masses[i] = result['mass']
        strengths[i] = result['compressive_strength']
        sources.append(result.get('source', 'Unknown'))
        all_results.append(result)

    return masses, strengths, sources, all_results
