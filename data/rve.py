"""RVE (Representative Volume Element) with 27 vertices and element enumeration.

The RVE is a 3x3x3 grid of vertices. Elements connect adjacent vertices
(26-connected neighborhood: max(|Δi|,|Δj|,|Δk|) = 1).
"""

import numpy as np
from itertools import combinations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RVE_SIZE, GRID_N, N_VERTICES, VERTEX_SPACING


def vertex_index(i: int, j: int, k: int) -> int:
    """Convert grid coordinates (i,j,k) to linear index 0..26."""
    return i * GRID_N * GRID_N + j * GRID_N + k


def index_to_grid(idx: int) -> tuple:
    """Convert linear index back to (i,j,k) grid coordinates."""
    k = idx % GRID_N
    j = (idx // GRID_N) % GRID_N
    i = idx // (GRID_N * GRID_N)
    return i, j, k


def generate_vertices() -> np.ndarray:
    """Generate 27 vertex positions scaled to RVE size.

    Returns:
        vertices: (27, 3) array of (x, y, z) positions in mm
    """
    vertices = np.zeros((N_VERTICES, 3))
    for i in range(GRID_N):
        for j in range(GRID_N):
            for k in range(GRID_N):
                idx = vertex_index(i, j, k)
                vertices[idx] = [
                    i * VERTEX_SPACING,
                    j * VERTEX_SPACING,
                    k * VERTEX_SPACING,
                ]
    return vertices


def enumerate_elements() -> list:
    """Enumerate all possible elements (edges) in the RVE.

    An element connects two vertices where max(|Δi|,|Δj|,|Δk|) = 1.
    This is the 26-connected neighborhood, giving face, edge, and body diagonals.

    Returns:
        elements: list of (v1, v2) tuples with 0-based vertex indices, sorted
        element_ids: dict mapping (v1, v2) -> 1-based element ID
    """
    elements = []
    for idx_a in range(N_VERTICES):
        ia, ja, ka = index_to_grid(idx_a)
        for idx_b in range(idx_a + 1, N_VERTICES):
            ib, jb, kb = index_to_grid(idx_b)
            di = abs(ia - ib)
            dj = abs(ja - jb)
            dk = abs(ka - kb)
            if max(di, dj, dk) == 1:
                elements.append((idx_a, idx_b))

    element_ids = {elem: i + 1 for i, elem in enumerate(elements)}
    return elements, element_ids


def get_element_length(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute Euclidean length between two vertices."""
    return np.linalg.norm(v2 - v1)


def get_element_lengths(vertices: np.ndarray, elements: list) -> np.ndarray:
    """Compute lengths for all elements.

    Returns:
        lengths: (N_elements,) array of element lengths in mm
    """
    lengths = np.array([
        get_element_length(vertices[v1], vertices[v2])
        for v1, v2 in elements
    ])
    return lengths


def get_element_direction(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Unit direction vector from v1 to v2."""
    d = v2 - v1
    return d / np.linalg.norm(d)


# Pre-compute commonly used structures
VERTICES = generate_vertices()
ELEMENTS, ELEMENT_IDS = enumerate_elements()
N_ELEMENTS = len(ELEMENTS)
ELEMENT_LENGTHS = get_element_lengths(VERTICES, ELEMENTS)


if __name__ == "__main__":
    print(f"RVE: {GRID_N}x{GRID_N}x{GRID_N} = {N_VERTICES} vertices")
    print(f"Vertex spacing: {VERTEX_SPACING} mm")
    print(f"RVE size: {RVE_SIZE}x{RVE_SIZE}x{RVE_SIZE} mm")
    print(f"Total possible elements: {N_ELEMENTS}")
    print(f"Element length range: {ELEMENT_LENGTHS.min():.2f} - {ELEMENT_LENGTHS.max():.2f} mm")
    print(f"\nElement types:")
    unique_lengths = np.unique(np.round(ELEMENT_LENGTHS, 4))
    for l in unique_lengths:
        count = np.sum(np.isclose(ELEMENT_LENGTHS, l))
        print(f"  Length {l:.4f} mm: {count} elements")
