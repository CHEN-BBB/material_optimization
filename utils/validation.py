"""Structural validation for generated lattice designs."""

import numpy as np
from collections import defaultdict
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.rve import ELEMENTS, N_ELEMENTS
from data.fingerprint import decode_fingerprint, encode_fingerprint, is_valid_structure


def check_connectivity(active_elements: set) -> bool:
    """Check if all elements form a single connected component.

    Args:
        active_elements: set of 1-based element IDs

    Returns:
        connected: True if all elements are connected
    """
    if len(active_elements) == 0:
        return False

    # Build vertex adjacency
    adj = defaultdict(set)
    for eid in active_elements:
        v1, v2 = ELEMENTS[eid - 1]
        adj[v1].add(v2)
        adj[v2].add(v1)

    # BFS from first vertex
    start = ELEMENTS[list(active_elements)[0] - 1][0]
    visited = set()
    queue = [start]
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        for neighbor in adj[node]:
            if neighbor not in visited:
                queue.append(neighbor)

    # Check all vertices in the structure are visited
    all_vertices = set()
    for eid in active_elements:
        v1, v2 = ELEMENTS[eid - 1]
        all_vertices.add(v1)
        all_vertices.add(v2)

    return visited >= all_vertices


def check_no_isolated_elements(active_elements: set) -> bool:
    """Check that no element is completely isolated (both endpoints disconnected).

    Args:
        active_elements: set of 1-based element IDs

    Returns:
        valid: True if no isolated elements
    """
    # Count connections per vertex
    vertex_count = defaultdict(int)
    for eid in active_elements:
        v1, v2 = ELEMENTS[eid - 1]
        vertex_count[v1] += 1
        vertex_count[v2] += 1

    for eid in active_elements:
        v1, v2 = ELEMENTS[eid - 1]
        if vertex_count[v1] < 2 and vertex_count[v2] < 2:
            return False

    return True


def validate_design(fingerprint: np.ndarray,
                     threshold: float = 0.5) -> dict:
    """Full validation of a lattice design.

    Args:
        fingerprint: (N_ELEMENTS,) binary/continuous array
        threshold: threshold for binarization

    Returns:
        result: dict with validation results and overall 'valid' flag
    """
    active = decode_fingerprint(fingerprint, threshold)

    connectivity = check_connectivity(active)
    no_isolated = check_no_isolated_elements(active)
    has_elements = len(active) > 0

    return {
        'n_elements': len(active),
        'has_elements': has_elements,
        'connectivity': connectivity,
        'no_isolated_elements': no_isolated,
        'valid': has_elements and connectivity and no_isolated
    }


def filter_valid_designs(fingerprints: np.ndarray,
                          threshold: float = 0.5) -> tuple:
    """Filter a batch of designs to only keep valid ones.

    Args:
        fingerprints: (n_samples, N_ELEMENTS) array
        threshold: binarization threshold

    Returns:
        valid_fps: (n_valid, N_ELEMENTS) array of valid fingerprints
        valid_mask: (n_samples,) boolean mask
    """
    valid_mask = np.zeros(len(fingerprints), dtype=bool)
    for i, fp in enumerate(fingerprints):
        result = validate_design(fp, threshold)
        valid_mask[i] = result['valid']

    return fingerprints[valid_mask], valid_mask
