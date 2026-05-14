"""Dataset generation, loading, and splitting for lattice optimization."""

import json
import sys
import os

import numpy as np
import pandas as pd
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, VIS_DIR, DEFAULT_N_SAMPLES, TRAIN_RATIO, VAL_RATIO
from data.rve import N_ELEMENTS
from data.fingerprint import (random_fingerprint, random_fingerprint_biased,
                               random_fingerprint_symmetric, decode_fingerprint)
from data.rve import ELEMENTS, N_VERTICES
from simulation.compression import run_compression_test
from simulation.fea import clean_force_displacement, run_fea_batch


SIM_VIS_DIR = VIS_DIR / "simulation"

# Total possible elements for this RVE (precomputed)
_TOTAL_ELEMENTS = N_ELEMENTS


def compute_graph_features(fingerprint: np.ndarray) -> np.ndarray:
    """Compute graph-level features from a lattice fingerprint.

    Features (7 total):
        0. relative_density: n_bars / total_possible_bars
        1. n_bars: number of active elements
        2. n_joints: number of connected vertices
        3. maxwell_number: b - (3j - 6), positive = overconstrained
        4. n_components: number of connected components
        5. avg_degree: average node degree (2 * n_bars / n_joints)
        6. largest_component_ratio: size of largest component / n_joints

    Args:
        fingerprint: (N_ELEMENTS,) binary array

    Returns:
        features: (7,) float32 array
    """
    active = decode_fingerprint(fingerprint)
    n_bars = len(active)

    if n_bars == 0:
        return np.zeros(7, dtype=np.float32)

    # Build adjacency and count joints
    adj = {}
    for eid in active:
        v1, v2 = ELEMENTS[eid - 1]
        adj.setdefault(v1, []).append(v2)
        adj.setdefault(v2, []).append(v1)

    joints = set(adj.keys())
    n_joints = len(joints)

    # Maxwell number
    maxwell_number = n_bars - (3 * n_joints - 6)

    # Connected components via BFS
    visited = set()
    n_components = 0
    largest_size = 0
    for node in joints:
        if node in visited:
            continue
        n_components += 1
        queue = [node]
        size = 0
        while queue:
            cur = queue.pop()
            if cur in visited:
                continue
            visited.add(cur)
            size += 1
            for nb in adj.get(cur, []):
                if nb not in visited:
                    queue.append(nb)
        largest_size = max(largest_size, size)

    avg_degree = 2.0 * n_bars / n_joints if n_joints > 0 else 0.0
    largest_ratio = largest_size / n_joints if n_joints > 0 else 0.0

    return np.array([
        n_bars / _TOTAL_ELEMENTS,   # relative_density
        n_bars,
        n_joints,
        maxwell_number,
        n_components,
        avg_degree,
        largest_ratio,
    ], dtype=np.float32)


GRAPH_FEATURE_NAMES = [
    'relative_density', 'n_bars', 'n_joints', 'maxwell_number',
    'n_components', 'avg_degree', 'largest_component_ratio',
]
N_GRAPH_FEATURES = len(GRAPH_FEATURE_NAMES)


def generate_dataset(n_samples: int = DEFAULT_N_SAMPLES,
                      min_elements: int = 5,
                      max_elements: int = 60,
                      use_ansys: bool = False,
                      symmetric: bool = False,
                      n_workers: Optional[int] = None,
                      save_path = None,
                      save_vis: bool = True,
                      verbose: bool = True) -> pd.DataFrame:
    """Generate a dataset of lattice configurations with FEA results.

    Args:
        n_samples: number of samples to generate
        min_elements: minimum number of active elements per lattice
        max_elements: maximum number of active elements per lattice
        use_ansys: use ANSYS for FEA
        symmetric: generate symmetric structures (octant + mirror)
        n_workers: number of parallel FEA workers (None = auto, 1 = serial)
        save_path: path to save CSV (None = auto)
        save_vis: save 3D visualization and force-displacement curve per sample
        verbose: print progress

    Returns:
        df: DataFrame with fingerprint columns + mass + compressive_strength + source
    """
    sim_name = "ANSYS" if use_ansys else "Python_FEA"
    # ANSYS cannot run multiple MAPDL instances in parallel
    parallel = (not use_ansys) and (n_workers is None or n_workers > 1)

    if verbose:
        print(f"Generating {n_samples} lattice configurations...")
        print(f"Simulation source: {sim_name}")
        if parallel:
            w = n_workers or os.cpu_count() or 4
            print(f"Parallel mode: {w} workers")
        if symmetric:
            print("Symmetry mode: octant + mirror (3 axial planes)")

    # Create visualization directory
    if save_vis:
        SIM_VIS_DIR.mkdir(parents=True, exist_ok=True)

    # Generate fingerprints and run FEA with mechanism retry
    fingerprints = np.zeros((n_samples, N_ELEMENTS), dtype=np.float32)
    masses = np.zeros(n_samples)
    strengths = np.zeros(n_samples)
    sources = []
    all_results = []

    def _gen_one():
        if symmetric:
            return random_fingerprint_symmetric((min_elements, max_elements))
        elif np.random.random() < 0.5:
            return random_fingerprint_biased((min_elements, max_elements))
        else:
            return random_fingerprint((min_elements, max_elements))

    if parallel:
        # --- Parallel path: batch generate + batch FEA, retry mechanisms ---
        collected = 0
        batch_size = max(n_workers or 4, 32)  # oversample to absorb mechanism attrition

        try:
            from tqdm import tqdm
            pbar = tqdm(total=n_samples, desc="Generating & simulating", unit="sample")
        except ImportError:
            pbar = None

        while collected < n_samples:
            need = n_samples - collected
            gen_count = int(need * 1.5) + batch_size  # overshoot ~50%
            fps = [_gen_one() for _ in range(gen_count)]
            active_list = [decode_fingerprint(fp) for fp in fps]

            results = run_fea_batch(active_list, use_ansys=use_ansys,
                                    n_workers=n_workers, verbose=False)

            for fp, result in zip(fps, results):
                if collected >= n_samples:
                    break
                if result['compressive_strength'] < 1e-6:
                    continue  # skip mechanism
                fingerprints[collected] = fp
                masses[collected] = result['mass']
                strengths[collected] = result['compressive_strength']
                sources.append(result.get('source', 'Python_FEA'))
                all_results.append(result)
                collected += 1
                if pbar:
                    pbar.update(1)
                    pbar.set_postfix_str(
                        f"strength={result['compressive_strength']:.1f} MPa "
                        f"({collected}/{n_samples})")

        if pbar:
            pbar.close()
    else:
        # --- Serial path (original logic) ---
        try:
            from tqdm import tqdm
            pbar = tqdm(total=n_samples, desc="Generating & simulating", unit="sample")
        except ImportError:
            pbar = None

        i = 0
        while i < n_samples:
            fp = _gen_one()
            result = run_compression_test(fp, use_ansys=use_ansys)

            if result['compressive_strength'] < 1e-6:
                if pbar:
                    pbar.set_postfix_str(f"sample {i}: mechanism, retrying...")
                continue

            fingerprints[i] = fp
            masses[i] = result['mass']
            strengths[i] = result['compressive_strength']
            sources.append(result.get('source', 'Unknown'))
            all_results.append(result)
            i += 1

            if pbar:
                pbar.update(1)
                pbar.set_postfix_str(f"strength={result['compressive_strength']:.1f} MPa")

        if pbar:
            pbar.close()

    # --- Clean force-displacement curves: remove ANSYS numerical spikes ---
    from config import RVE_SIZE
    face_area = RVE_SIZE * RVE_SIZE
    n_cleaned = 0
    for i, result in enumerate(all_results):
        fd = result.get('force_displacement', [])
        if not fd:
            continue
        cleaned_fd = clean_force_displacement(fd)
        if len(cleaned_fd) < len(fd):
            n_cleaned += 1
        # Recompute strength from cleaned peak force
        peak_force = max(f for _, f in cleaned_fd) if cleaned_fd else 0.0
        new_strength = peak_force / face_area
        strengths[i] = new_strength
        result['compressive_strength'] = new_strength
        result['force_displacement'] = cleaned_fd
        result['force_displacement_truncated'] = len(cleaned_fd) < len(fd)

    if n_cleaned > 0 and verbose:
        print(f"\nSpike cleaning: {n_cleaned}/{len(all_results)} curves truncated")

    sim_name = sources[0] if sources else "Unknown"

    # Save per-sample visualizations
    if save_vis and verbose:
        print(f"\nSaving visualizations to {SIM_VIS_DIR}/")

    if save_vis:
        _save_sample_visualizations(fingerprints, all_results, verbose)

    # Build DataFrame
    fp_cols = [f"elem_{i+1}" for i in range(N_ELEMENTS)]
    data = fingerprints.copy()
    df = pd.DataFrame(data, columns=fp_cols)
    df['mass'] = masses
    df['compressive_strength'] = strengths
    df['source'] = sources

    # Save
    if save_path is None:
        save_path = str(DATA_DIR / "lattice_dataset.csv")
    df.to_csv(save_path, index=False)

    # Save force-displacement curves as JSON
    fd_path = str(DATA_DIR / "force_displacement_curves.json")
    fd_data = {}
    for i, result in enumerate(all_results):
        fd = result.get('force_displacement', [])
        # Convert to list of [disp, force] pairs (ensure plain floats)
        fd_data[str(i)] = [[float(d), float(f)] for d, f in fd]
    with open(fd_path, 'w') as f:
        json.dump(fd_data, f, indent=2)

    if verbose:
        print(f"\nDataset saved to {save_path}")
        print(f"FD curves saved to {fd_path}")
        print(f"  Samples: {len(df)}")
        print(f"  Mass range: {masses.min():.6f} - {masses.max():.6f} kg")
        print(f"  Strength range: {strengths.min():.2f} - {strengths.max():.2f} MPa")
        # Count by source
        for src in set(sources):
            cnt = sources.count(src)
            print(f"  Source '{src}': {cnt} samples")

    return df


def _save_sample_visualizations(fingerprints: np.ndarray,
                                 all_results: list,
                                 verbose: bool):
    """Save 3D lattice plot and force-displacement curve for each sample."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        if verbose:
            print("  matplotlib not available, skipping plots")
        return

    from data.rve import VERTICES, ELEMENTS
    from config import RVE_SIZE
    from data.fingerprint import decode_fingerprint, fingerprint_to_edges

    n = len(fingerprints)
    for i in range(n):
        fp = fingerprints[i]
        result = all_results[i]
        sample_dir = SIM_VIS_DIR / f"sample_{i:04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # --- 3D lattice plot ---
        try:
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection='3d')

            edges = fingerprint_to_edges(fp)
            active_ids = decode_fingerprint(fp)

            # Draw elements as lines
            for eid in active_ids:
                idx = eid - 1
                v1, v2 = ELEMENTS[idx]
                p1, p2 = VERTICES[v1], VERTICES[v2]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                        'b-', linewidth=1.5, alpha=0.8)

            # Draw vertices
            active_vertices = set()
            for v1, v2 in edges:
                active_vertices.add(v1)
                active_vertices.add(v2)
            for v_idx in active_vertices:
                ax.scatter(*VERTICES[v_idx], c='red', s=30, zorder=5)

            # Draw RVE bounding box
            R = RVE_SIZE
            for s, e in [(0, R)]:
                ax.plot([s, e], [s, s], [s, s], 'k--', alpha=0.2)
                ax.plot([s, e], [e, e], [s, s], 'k--', alpha=0.2)
                ax.plot([s, e], [s, s], [e, e], 'k--', alpha=0.2)
                ax.plot([s, e], [e, e], [e, e], 'k--', alpha=0.2)
                ax.plot([s, s], [s, e], [s, s], 'k--', alpha=0.2)
                ax.plot([e, e], [s, e], [s, s], 'k--', alpha=0.2)
                ax.plot([s, s], [s, e], [e, e], 'k--', alpha=0.2)
                ax.plot([e, e], [s, e], [e, e], 'k--', alpha=0.2)
                ax.plot([s, s], [s, s], [s, e], 'k--', alpha=0.2)
                ax.plot([e, e], [s, s], [s, e], 'k--', alpha=0.2)
                ax.plot([s, s], [e, e], [s, e], 'k--', alpha=0.2)
                ax.plot([e, e], [e, e], [s, e], 'k--', alpha=0.2)

            ax.set_xlabel('X (mm)')
            ax.set_ylabel('Y (mm)')
            ax.set_zlabel('Z (mm)')
            ax.set_title(f'Sample {i} | {len(active_ids)} elements | '
                          f'mass={result["mass"]:.4g} kg | '
                          f'strength={result["compressive_strength"]:.1f} MPa')
            ax.set_xlim(0, R)
            ax.set_ylim(0, R)
            ax.set_zlim(0, R)

            fig.tight_layout()
            fig.savefig(str(sample_dir / "lattice_3d.png"), dpi=100)
            plt.close(fig)
        except Exception as e:
            if verbose:
                print(f"  Sample {i}: 3D plot failed: {e}")

        # --- Force-displacement curve ---
        try:
            fd = result.get('force_displacement', [])
            if fd and len(fd) > 0:
                disp = [p[0] for p in fd]
                force = [p[1] for p in fd]

                fig, ax = plt.subplots(figsize=(8, 5))
                truncated = result.get('force_displacement_truncated', False)
                color = 'orange' if truncated else 'b-o'
                label = 'cleaned (truncated)' if truncated else None
                ax.plot(disp, force, 'b-o' if not truncated else 'r-o',
                        linewidth=1.5, markersize=3, label=label)
                ax.set_xlabel('Displacement (mm)', fontsize=12)
                ax.set_ylabel('Reaction Force (N)', fontsize=12)
                title = f'Sample {i} Compression | {result.get("source", "N/A")}'
                if truncated:
                    title += ' [SPIKES REMOVED]'
                ax.set_title(title, fontsize=13)
                ax.grid(True, alpha=0.3)
                if truncated:
                    ax.legend(fontsize=11)

                # Mark collapse point if applicable
                if result.get('collapsed', False):
                    max_d = result.get('max_displacement', 0)
                    ax.axvline(x=max_d, color='r', linestyle='--',
                               label=f'Collapse @ {max_d:.2f} mm')
                    ax.legend(fontsize=11)

                fig.tight_layout()
                fig.savefig(str(sample_dir / "force_displacement.png"), dpi=100)
                plt.close(fig)
        except Exception as e:
            if verbose:
                print(f"  Sample {i}: FD plot failed: {e}")

    if verbose:
        print(f"  Saved {n} sample visualizations")


def load_dataset(path = None) -> pd.DataFrame:
    """Load dataset from CSV.

    Args:
        path: path to CSV file (None = default location)

    Returns:
        df: DataFrame
    """
    if path is None:
        path = str(DATA_DIR / "lattice_dataset.csv")
    return pd.read_csv(path)


def split_dataset(df: pd.DataFrame,
                   train_ratio: float = TRAIN_RATIO,
                   val_ratio: float = VAL_RATIO,
                   seed: int = 42) -> tuple:
    """Split dataset into train/val/test sets.

    Returns:
        train_df, val_df, test_df: DataFrames
    """
    n = len(df)
    indices = np.random.RandomState(seed).permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]


def get_features_targets(df: pd.DataFrame,
                          use_graph_features: bool = False) -> tuple:
    """Extract features (fingerprints) and targets (mass, strength) from DataFrame.

    Args:
        df: DataFrame with elem_* columns + mass + compressive_strength
        use_graph_features: if True, append 7 graph-level features to fingerprint

    Returns:
        X: (n_samples, N_ELEMENTS) or (n_samples, N_ELEMENTS + 7) array
        y: (n_samples, 2) array of [mass, compressive_strength]
    """
    fp_cols = [f"elem_{i+1}" for i in range(N_ELEMENTS)]
    X = df[fp_cols].values.astype(np.float32)
    y = df[['mass', 'compressive_strength']].values.astype(np.float32)

    if use_graph_features:
        graph_feats = np.array([
            compute_graph_features(df[fp_cols].iloc[i].to_numpy())
            for i in range(len(df))
        ], dtype=np.float32)
        X = np.hstack([X, graph_feats])

    return X, y


if __name__ == "__main__":
    df = generate_dataset(n_samples=10, verbose=True)
    print(f"\nDataset shape: {df.shape}")
    print(df.head())
