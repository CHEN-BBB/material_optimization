"""Maxwell criterion for classifying lattice structures.

Maxwell's criterion for 3D pin-jointed frames:
    b = 3j - 6
where b = number of bars, j = number of joints (vertices).

- b > 3j - 6: overconstrained (stretching dominant)
- b = 3j - 6: just rigid (kinematically determinate)
- b < 3j - 6: underconstrained (mechanism / bending dominant with rigid joints)
"""

import numpy as np
from collections import Counter
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.rve import ELEMENTS
from data.fingerprint import decode_fingerprint


def maxwell_criterion(active_elements: set) -> dict:
    """Apply Maxwell's criterion to a set of active elements.

    Args:
        active_elements: set of 1-based element IDs

    Returns:
        result: dict with:
            - n_bars: number of bars (elements)
            - n_joints: number of joints (unique vertices)
            - maxwell_number: b - (3j - 6)
            - classification: 'stretching_dominant', 'just_rigid', or 'bending_dominant'
    """
    # Count unique joints
    joints = set()
    for eid in active_elements:
        v1, v2 = ELEMENTS[eid - 1]
        joints.add(v1)
        joints.add(v2)

    n_bars = len(active_elements)
    n_joints = len(joints)

    # Maxwell number: positive = overconstrained
    maxwell_b = 3 * n_joints - 6
    maxwell_number = n_bars - maxwell_b

    if maxwell_number > 0:
        classification = 'stretching_dominant'
    elif maxwell_number == 0:
        classification = 'just_rigid'
    else:
        classification = 'bending_dominant'

    return {
        'n_bars': n_bars,
        'n_joints': n_joints,
        'maxwell_number': maxwell_number,
        'classification': classification
    }


def maxwell_from_fingerprint(fingerprint: np.ndarray,
                              threshold: float = 0.5) -> dict:
    """Apply Maxwell criterion from a fingerprint vector."""
    active = decode_fingerprint(fingerprint, threshold)
    return maxwell_criterion(active)


if __name__ == "__main__":
    from data.fingerprint import random_fingerprint

    fp = random_fingerprint((10, 30))
    active = decode_fingerprint(fp)
    result = maxwell_criterion(active)
    print(f"Bars: {result['n_bars']}, Joints: {result['n_joints']}")
    print(f"Maxwell number: {result['maxwell_number']}")
    print(f"Classification: {result['classification']}")
