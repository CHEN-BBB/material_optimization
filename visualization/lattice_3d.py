"""3D visualization of lattice structures using PyVista."""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RVE_SIZE, TRUSS_DIAMETER, VIS_DIR
from data.rve import VERTICES, ELEMENTS, N_ELEMENTS
from data.fingerprint import decode_fingerprint, fingerprint_to_edges


def visualize_lattice(fingerprint: np.ndarray, title: str = "Lattice Structure",
                       stresses: dict = None, save_path: str = None,
                       show: bool = True) -> None:
    """Render a 3D lattice structure.

    Args:
        fingerprint: (N_ELEMENTS,) binary array
        title: plot title
        stresses: optional dict mapping element_id -> stress value for coloring
        save_path: path to save screenshot (None = don't save)
        show: show interactive window
    """
    try:
        import pyvista as pv
    except ImportError:
        print("PyVista not installed. Install with: pip install pyvista")
        return

    plotter = pv.Plotter(title=title, off_screen=(save_path is not None and not show))
    plotter.set_background('white')

    edges = fingerprint_to_edges(fingerprint)
    active_ids = decode_fingerprint(fingerprint)

    # Draw elements as cylinders
    for eid in active_ids:
        idx = eid - 1
        v1, v2 = ELEMENTS[idx]
        p1 = VERTICES[v1]
        p2 = VERTICES[v2]

        # Create cylinder between p1 and p2
        line = pv.Line(p1, p2)
        tube = line.tube(radius=TRUSS_DIAMETER / 2)

        # Color by stress if available
        if stresses and eid in stresses:
            stress_val = abs(stresses[eid])
            color_val = min(stress_val / 48.0, 1.0)  # normalize to [0, 1]
            color = [color_val, 0.2, 1.0 - color_val]  # blue to red
        else:
            color = [0.3, 0.5, 0.8]

        plotter.add_mesh(tube, color=color, opacity=0.9)

    # Draw vertices as spheres
    active_vertices = set()
    for v1, v2 in edges:
        active_vertices.add(v1)
        active_vertices.add(v2)

    for v_idx in active_vertices:
        sphere = pv.Sphere(radius=TRUSS_DIAMETER * 0.7, center=VERTICES[v_idx])
        plotter.add_mesh(sphere, color=[0.8, 0.2, 0.2])

    # Draw RVE bounding box
    bbox = pv.Cube(center=[RVE_SIZE/2, RVE_SIZE/2, RVE_SIZE/2],
                    x_length=RVE_SIZE, y_length=RVE_SIZE, z_length=RVE_SIZE)
    plotter.add_mesh(bbox, style='wireframe', color='gray', line_width=1)

    # Add axes
    plotter.add_axes()
    plotter.view_isometric()

    if save_path:
        plotter.show(auto_close=False, interactive=False)
        plotter.screenshot(save_path)

    if show:
        plotter.show()


def visualize_comparison(fingerprints: list, titles: list = None,
                          save_path: str = None) -> None:
    """Visualize multiple lattice structures side by side.

    Args:
        fingerprints: list of (N_ELEMENTS,) binary arrays
        titles: list of titles for each subplot
        save_path: path to save screenshot
    """
    try:
        import pyvista as pv
    except ImportError:
        print("PyVista not installed.")
        return

    n = len(fingerprints)
    if titles is None:
        titles = [f"Lattice {i+1}" for i in range(n)]

    plotter = pv.Plotter(shape=(1, n), titles=titles)
    plotter.set_background('white')

    for i, fp in enumerate(fingerprints):
        plotter.subplot(0, i)
        edges = fingerprint_to_edges(fp)
        active_ids = decode_fingerprint(fp)

        for eid in active_ids:
            idx = eid - 1
            v1, v2 = ELEMENTS[idx]
            line = pv.Line(VERTICES[v1], VERTICES[v2])
            tube = line.tube(radius=TRUSS_DIAMETER / 2)
            plotter.add_mesh(tube, color=[0.3, 0.5, 0.8], opacity=0.9)

        active_vertices = set()
        for v1, v2 in edges:
            active_vertices.add(v1)
            active_vertices.add(v2)
        for v_idx in active_vertices:
            sphere = pv.Sphere(radius=TRUSS_DIAMETER * 0.7, center=VERTICES[v_idx])
            plotter.add_mesh(sphere, color=[0.8, 0.2, 0.2])

        bbox = pv.Cube(center=[RVE_SIZE/2, RVE_SIZE/2, RVE_SIZE/2],
                        x_length=RVE_SIZE, y_length=RVE_SIZE, z_length=RVE_SIZE)
        plotter.add_mesh(bbox, style='wireframe', color='gray')
        plotter.add_axes()

    if save_path:
        plotter.show(auto_close=False, interactive=False)
        plotter.screenshot(save_path)
    plotter.show()


def visualize_stress_distribution(fingerprint: np.ndarray, stresses: dict,
                                    save_path: str = None) -> None:
    """Visualize stress distribution on lattice elements.

    Args:
        fingerprint: (N_ELEMENTS,) binary array
        stresses: dict mapping element_id -> stress value (MPa)
        save_path: path to save screenshot
    """
    visualize_lattice(fingerprint, title="Stress Distribution",
                       stresses=stresses, save_path=save_path, show=True)
