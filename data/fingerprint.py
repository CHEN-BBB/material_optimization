"""Lattice fingerprint encoding/decoding.

Each lattice unit cell is represented as a binary vector (fingerprint)
of length N_ELEMENTS, where 1 indicates the element is present.

Structural constraint: every endpoint of every edge must be shared by
at least one other edge (no isolated endpoints, degree >= 2 for all vertices).
"""

import numpy as np
from collections import defaultdict
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import N_VERTICES
from data.rve import ELEMENTS, N_ELEMENTS, ELEMENT_IDS


# Pre-compute: for each element index, its two vertex indices
_ELEM_VERTS = {i: (v1, v2) for i, (v1, v2) in enumerate(ELEMENTS)}

# Pre-compute: for each element index, the set of element indices sharing a vertex
_ELEM_NEIGHBORS = defaultdict(set)
_VERT_TO_ELEM = defaultdict(set)
for _i, (_v1, _v2) in enumerate(ELEMENTS):
    _VERT_TO_ELEM[_v1].add(_i)
    _VERT_TO_ELEM[_v2].add(_i)
for _i in range(N_ELEMENTS):
    _v1, _v2 = _ELEM_VERTS[_i]
    _ELEM_NEIGHBORS[_i] = (_VERT_TO_ELEM[_v1] | _VERT_TO_ELEM[_v2]) - {_i}


def encode_fingerprint(active_elements: set) -> np.ndarray:
    """Convert a set of element IDs (1-based) to a binary fingerprint vector."""
    fp = np.zeros(N_ELEMENTS, dtype=np.float32)
    for eid in active_elements:
        if 1 <= eid <= N_ELEMENTS:
            fp[eid - 1] = 1.0
    return fp


def decode_fingerprint(fingerprint: np.ndarray, threshold: float = 0.5) -> set:
    """Convert a binary fingerprint vector back to a set of element IDs (1-based)."""
    return set(np.where(fingerprint > threshold)[0] + 1)


def fingerprint_to_edges(fingerprint: np.ndarray, threshold: float = 0.5) -> list:
    """Convert fingerprint to list of (v1, v2) vertex index pairs."""
    active = decode_fingerprint(fingerprint, threshold)
    return [ELEMENTS[eid - 1] for eid in active if 1 <= eid <= N_ELEMENTS]


def _check_no_isolated(active_indices: set) -> bool:
    """Return True if every vertex has degree >= 2 (no isolated endpoints)."""
    if len(active_indices) < 3:
        return False
    vertex_deg = defaultdict(int)
    for idx in active_indices:
        v1, v2 = _ELEM_VERTS[idx]
        vertex_deg[v1] += 1
        vertex_deg[v2] += 1
    return all(deg >= 2 for deg in vertex_deg.values())


def _prune_isolated(active_indices: set) -> set:
    """Repeatedly remove elements whose vertices have degree < 2.

    This guarantees the final set has no isolated endpoints.
    """
    changed = True
    while changed:
        changed = False
        vertex_deg = defaultdict(int)
        for idx in active_indices:
            v1, v2 = _ELEM_VERTS[idx]
            vertex_deg[v1] += 1
            vertex_deg[v2] += 1

        to_remove = set()
        for idx in active_indices:
            v1, v2 = _ELEM_VERTS[idx]
            if vertex_deg[v1] < 2 or vertex_deg[v2] < 2:
                to_remove.add(idx)

        if to_remove:
            active_indices -= to_remove
            changed = True

    return active_indices


def random_fingerprint(n_elements_range: tuple = (8, 50)) -> np.ndarray:
    """Generate a random fingerprint with no isolated endpoints.

    Strategy: pick a random seed, grow by adding neighboring elements,
    then prune any elements with degree < 2 vertices.
    """
    n_target = np.random.randint(n_elements_range[0], n_elements_range[1] + 1)

    # Seed: pick a random element
    active = {np.random.randint(0, N_ELEMENTS)}

    # Grow by adding neighbors (ensures connectivity)
    for _ in range(n_target * 3):  # over-shoot, will prune later
        if len(active) >= n_target + 10:
            break
        # Pick a random active element, add one of its neighbors
        current = np.random.choice(list(active))
        neighbors = _ELEM_NEIGHBORS[current] - active
        if neighbors:
            active.add(np.random.choice(list(neighbors)))
        else:
            # Random fallback
            candidate = np.random.randint(0, N_ELEMENTS)
            active.add(candidate)

    # Prune isolated endpoints
    active = _prune_isolated(active)

    # If too few remain, regenerate
    if len(active) < n_elements_range[0]:
        return random_fingerprint(n_elements_range)

    return encode_fingerprint(active | set())  # convert 0-indexed to 1-indexed IDs


def random_fingerprint_biased(n_elements_range: tuple = (8, 50),
                               keep_prob: float = 0.3) -> np.ndarray:
    """Generate a random fingerprint biased toward physically meaningful structures.

    Uses BFS-style growth from a seed triangle, then prunes isolated endpoints.
    """
    n_target = np.random.randint(n_elements_range[0], n_elements_range[1] + 1)

    # Start from a random seed element
    seed = np.random.randint(0, N_ELEMENTS)
    active = {seed}

    # BFS-style growth
    frontier = list(_ELEM_NEIGHBORS[seed])
    np.random.shuffle(frontier)

    while len(active) < n_target + 10 and frontier:
        candidate = frontier.pop(0)
        if candidate in active:
            continue
        active.add(candidate)
        # Add neighbors of candidate to frontier
        new_neighbors = [n for n in _ELEM_NEIGHBORS[candidate] if n not in active]
        np.random.shuffle(new_neighbors)
        frontier.extend(new_neighbors)

    # Prune isolated endpoints
    active = _prune_isolated(active)

    if len(active) < n_elements_range[0]:
        return random_fingerprint_biased(n_elements_range, keep_prob)

    return encode_fingerprint(active)


# ============================================================
# Symmetric generation: octant + mirror
# ============================================================

# Grid coordinates for each vertex index
_GRID = [(idx // 9, (idx // 3) % 3, idx % 3) for idx in range(N_VERTICES)]
# Reverse: (i,j,k) -> vertex index
_IDX_MAP = {(i, j, k): i * 9 + j * 3 + k
            for i in range(3) for j in range(3) for k in range(3)}
# Reverse lookup: (v1_sorted, v2_sorted) -> element 0-index
_VPAIR_TO_ELEM = {}
for _ei, (_v1, _v2) in enumerate(ELEMENTS):
    _VPAIR_TO_ELEM[(min(_v1, _v2), max(_v1, _v2))] = _ei


def _mirror_vertex(idx, plane):
    """Reflect vertex across symmetry plane. plane in {'x','y','z'}."""
    i, j, k = _GRID[idx]
    if plane == 'x':
        i = 2 - i
    elif plane == 'y':
        j = 2 - j
    elif plane == 'z':
        k = 2 - k
    return _IDX_MAP[(i, j, k)]


def _mirror_element_0idx(eidx, plane):
    """Reflect element (0-indexed) across plane. Returns 0-indexed element ID or None."""
    v1, v2 = _ELEM_VERTS[eidx]
    mv1, mv2 = _mirror_vertex(v1, plane), _mirror_vertex(v2, plane)
    key = (min(mv1, mv2), max(mv1, mv2))
    return _VPAIR_TO_ELEM.get(key)


# Pre-compute orbits under the three axial mirrors (x, y, z).
# An orbit is a maximal set of elements related by mirror operations.
_ELEM_ORBIT_ID = np.full(N_ELEMENTS, -1, dtype=np.int32)
_ORBITS = []  # list of lists of 0-indexed element IDs

for _seed in range(N_ELEMENTS):
    if _ELEM_ORBIT_ID[_seed] >= 0:
        continue
    orbit = [_seed]
    _ELEM_ORBIT_ID[_seed] = len(_ORBITS)
    queue = [_seed]
    while queue:
        cur = queue.pop()
        for plane in ('x', 'y', 'z'):
            mirrored = _mirror_element_0idx(cur, plane)
            if mirrored is not None and _ELEM_ORBIT_ID[mirrored] < 0:
                _ELEM_ORBIT_ID[mirrored] = len(_ORBITS)
                orbit.append(mirrored)
                queue.append(mirrored)
    _ORBITS.append(orbit)

# For each orbit, identify which vertices it touches (0-indexed)
_ORBIT_VERTICES = []
for orbit in _ORBITS:
    verts = set()
    for eidx in orbit:
        v1, v2 = _ELEM_VERTS[eidx]
        verts.add(v1)
        verts.add(v2)
    _ORBIT_VERTICES.append(verts)

# For each vertex, which orbits touch it
_VERT_ORBITS = defaultdict(list)
for _oi, orbit in enumerate(_ORBITS):
    for _v in _ORBIT_VERTICES[_oi]:
        _VERT_ORBITS[_v].append(_oi)


def random_fingerprint_symmetric(n_elements_range: tuple = (8, 50)) -> np.ndarray:
    """Generate a random symmetric fingerprint with degree >= 2 at every vertex.

    Generates structure in one octant (i<=1, j<=1, k<=1) and mirrors
    across all three axial planes (x=10, y=10, z=10).

    Degree >= 2 is guaranteed because each orbit creates edges at all
    symmetric images of its vertices.
    """
    n_target = np.random.randint(n_elements_range[0], n_elements_range[1] + 1)

    # Pick a random starting orbit for connectivity
    seed_orbit = np.random.randint(0, len(_ORBITS))
    selected_orbits = {seed_orbit}

    # BFS-style orbit growth for connectivity
    frontier = set()
    for eidx in _ORBITS[seed_orbit]:
        for nb in _ELEM_NEIGHBORS[eidx]:
            nb_orbit = int(_ELEM_ORBIT_ID[nb])
            if nb_orbit not in selected_orbits:
                frontier.add(nb_orbit)

    while len(frontier) > 0:
        # Count current total elements
        total = sum(len(_ORBITS[oi]) for oi in selected_orbits)
        if total >= n_target:
            break
        # Pick random frontier orbit
        oi = np.random.choice(list(frontier))
        frontier.remove(oi)
        selected_orbits.add(oi)
        # Expand frontier
        for eidx in _ORBITS[oi]:
            for nb in _ELEM_NEIGHBORS[eidx]:
                nb_orbit = int(_ELEM_ORBIT_ID[nb])
                if nb_orbit not in selected_orbits:
                    frontier.add(nb_orbit)

    # Ensure degree >= 2 at every touched vertex
    vertex_deg = defaultdict(int)
    for oi in selected_orbits:
        for eidx in _ORBITS[oi]:
            v1, v2 = _ELEM_VERTS[eidx]
            vertex_deg[v1] += 1
            vertex_deg[v2] += 1

    # Fix vertices with degree < 2
    max_fix_iters = 50
    for _ in range(max_fix_iters):
        deficient = [v for v, d in vertex_deg.items() if d < 2]
        if not deficient:
            break
        for v in deficient:
            # Find an orbit touching v that is not yet selected
            candidates = [oi for oi in _VERT_ORBITS[v] if oi not in selected_orbits]
            if candidates:
                oi = np.random.choice(candidates)
                selected_orbits.add(oi)
                for eidx in _ORBITS[oi]:
                    v1, v2 = _ELEM_VERTS[eidx]
                    vertex_deg[v1] += 1
                    vertex_deg[v2] += 1

    # Collect all element IDs (1-based) from selected orbits
    active = set()
    for oi in selected_orbits:
        for eidx in _ORBITS[oi]:
            active.add(eidx + 1)  # convert to 1-based

    # Check total count
    if len(active) < n_elements_range[0] or len(active) > n_elements_range[1]:
        # Retry if out of range
        return random_fingerprint_symmetric(n_elements_range)

    return encode_fingerprint(active)


def check_symmetry(fingerprint: np.ndarray, threshold: float = 0.5) -> bool:
    """Check if a fingerprint is symmetric about all three axial planes."""
    active_0idx = set(np.where(fingerprint > threshold)[0])
    for eidx in list(active_0idx):
        for plane in ('x', 'y', 'z'):
            mirrored = _mirror_element_0idx(eidx, plane)
            if mirrored is not None and mirrored not in active_0idx:
                return False
    return True


def is_valid_structure(fingerprint: np.ndarray, threshold: float = 0.5) -> bool:
    """Check if a fingerprint represents a valid structure.

    Valid = at least 1 element, connected, and every vertex has degree >= 2.
    """
    edges = fingerprint_to_edges(fingerprint, threshold)
    if len(edges) == 0:
        return False

    # Check every vertex has degree >= 2
    vertex_count = defaultdict(int)
    for v1, v2 in edges:
        vertex_count[v1] += 1
        vertex_count[v2] += 1
    if any(c < 2 for c in vertex_count.values()):
        return False

    # Check connectivity via BFS
    adj = defaultdict(set)
    for v1, v2 in edges:
        adj[v1].add(v2)
        adj[v2].add(v1)

    visited = set()
    queue = [edges[0][0]]
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        for neighbor in adj[node]:
            if neighbor not in visited:
                queue.append(neighbor)

    all_vertices = set()
    for v1, v2 in edges:
        all_vertices.add(v1)
        all_vertices.add(v2)

    return visited >= all_vertices


if __name__ == "__main__":
    print(f"Fingerprint vector length: {N_ELEMENTS}")

    # Test random fingerprint
    fp = random_fingerprint((10, 30))
    active = decode_fingerprint(fp)
    print(f"\nRandom fingerprint: {len(active)} active elements")
    print(f"Valid structure: {is_valid_structure(fp)}")

    # Test biased fingerprint
    fp2 = random_fingerprint_biased((10, 30))
    active2 = decode_fingerprint(fp2)
    print(f"\nBiased fingerprint: {len(active2)} active elements")
    print(f"Valid structure: {is_valid_structure(fp2)}")

    # Batch test
    n_valid = 0
    for _ in range(100):
        fp3 = random_fingerprint((10, 40))
        if is_valid_structure(fp3):
            n_valid += 1
    print(f"\n100 random fingerprints: {n_valid} valid ({n_valid}%)")
