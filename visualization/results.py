"""Results visualization: predictions vs actual, Pareto front, latent space."""

import matplotlib.pyplot as plt
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VIS_DIR


def plot_predictions_vs_actual(y_true: np.ndarray, y_pred: np.ndarray,
                                target_names: list = None,
                                model_name: str = "Model",
                                save_path: str = None) -> None:
    """Scatter plots of predicted vs actual values.

    Args:
        y_true: (n, 2) actual values
        y_pred: (n, 2) predicted values
        target_names: list of target names
        model_name: model name for title
        save_path: path to save figure
    """
    if target_names is None:
        target_names = ['Mass (kg)', 'Compressive Strength (MPa)']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for i, (ax, name) in enumerate(zip(axes, target_names)):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.5, s=20, c='steelblue')

        # Perfect prediction line
        lims = [min(y_true[:, i].min(), y_pred[:, i].min()),
                max(y_true[:, i].max(), y_pred[:, i].max())]
        ax.plot(lims, lims, 'r--', linewidth=2, label='Perfect')

        # R² annotation
        ss_res = np.sum((y_true[:, i] - y_pred[:, i]) ** 2)
        ss_tot = np.sum((y_true[:, i] - np.mean(y_true[:, i])) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        ax.annotate(f'R² = {r2:.4f}', xy=(0.05, 0.95),
                    xycoords='axes fraction', fontsize=12,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel(f'Actual {name}', fontsize=12)
        ax.set_ylabel(f'Predicted {name}', fontsize=12)
        ax.set_title(f'{model_name}: {name}', fontsize=13)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_pareto_front(masses: np.ndarray, strengths: np.ndarray,
                       generated_masses: np.ndarray = None,
                       generated_strengths: np.ndarray = None,
                       save_path: str = None) -> None:
    """Plot mass vs strength Pareto front.

    Args:
        masses: training data masses
        strengths: training data strengths
        generated_masses: generated design masses (optional)
        generated_strengths: generated design strengths (optional)
        save_path: path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    # Training data
    ax.scatter(masses, strengths, alpha=0.3, s=15, c='gray', label='Training Data')

    # Generated designs
    if generated_masses is not None:
        ax.scatter(generated_masses, generated_strengths, alpha=0.7, s=40,
                   c='red', marker='*', label='Generated Designs')

    # Compute and plot Pareto front
    all_points = np.column_stack([
        np.concatenate([masses, generated_masses]) if generated_masses is not None else masses,
        np.concatenate([strengths, generated_strengths]) if generated_strengths is not None else strengths
    ])

    # Sort by mass
    sorted_idx = np.argsort(all_points[:, 0])
    sorted_points = all_points[sorted_idx]

    # Find Pareto front (maximize strength, minimize mass)
    pareto = [sorted_points[0]]
    for p in sorted_points[1:]:
        if p[1] > pareto[-1][1]:
            pareto.append(p)
    pareto = np.array(pareto)

    ax.plot(pareto[:, 0], pareto[:, 1], 'g-o', linewidth=2, markersize=6,
            label='Pareto Front')

    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Compressive Strength (MPa)', fontsize=12)
    ax.set_title('Mass vs Compressive Strength', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_latent_space(z: np.ndarray, labels: np.ndarray = None,
                       method: str = 'tsne', save_path: str = None) -> None:
    """Visualize latent space using t-SNE or UMAP.

    Args:
        z: (n_samples, latent_dim) latent vectors
        labels: (n_samples,) optional labels for coloring
        method: 'tsne' or 'umap'
        save_path: path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    if method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42)
    else:
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
        except ImportError:
            print("UMAP not installed, falling back to t-SNE")
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, random_state=42)

    z_2d = reducer.fit_transform(z)

    if labels is not None:
        scatter = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=labels, cmap='viridis',
                              alpha=0.6, s=20)
        plt.colorbar(scatter, ax=ax, label='Label')
    else:
        ax.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.6, s=20, c='steelblue')

    ax.set_title(f'{method.upper()} Latent Space Visualization', fontsize=14)
    ax.set_xlabel('Component 1', fontsize=12)
    ax.set_ylabel('Component 2', fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_property_distribution(properties: np.ndarray, labels: list = None,
                                 save_path: str = None,
                                 n_elements: np.ndarray = None,
                                 rel_density: np.ndarray = None) -> None:
    """Plot distribution of mass, strength, Gibson-Ashby, and element count.

    Args:
        properties: (n, 2) [mass, strength]
        labels: optional list of label arrays for different groups
        save_path: path to save figure
        n_elements: (n,) array of element counts per sample
        rel_density: (n,) array of relative density values
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    names = ['Mass (kg)', 'Compressive Strength (MPa)']

    # --- Top row: mass and strength distributions ---
    for i, (ax, name) in enumerate(zip(axes[0], names)):
        if labels is not None:
            for j, label_set in enumerate(labels):
                mask = label_set.astype(bool)
                ax.hist(properties[mask, i], bins=30, alpha=0.5, label=f'Group {j}')
        else:
            ax.hist(properties[:, i], bins=30, alpha=0.7, color='steelblue')

        ax.set_xlabel(name, fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'Distribution of {name}', fontsize=13)
        ax.grid(True, alpha=0.3)
        if labels is not None:
            ax.legend()

    # --- Bottom-left: Gibson-Ashby plot (relative density vs strength) ---
    ax_ga = axes[1, 0]
    if rel_density is not None:
        strength = properties[:, 1]
        mask = strength > 0
        ax_ga.scatter(rel_density[mask], strength[mask], alpha=0.6, s=30,
                       c='steelblue', edgecolors='navy', linewidths=0.5)

        # Power-law fit: sigma = C * (rho/rho_s)^n  =>  log(sigma) = log(C) + n*log(rho/rho_s)
        rd = rel_density[mask]
        st = strength[mask]
        valid = (rd > 0) & (st > 0)
        if np.sum(valid) >= 3:
            log_rd = np.log10(rd[valid])
            log_st = np.log10(st[valid])
            coeffs = np.polyfit(log_rd, log_st, 1)
            n_exp, log_C = coeffs
            rd_fit = np.logspace(log_rd.min(), log_rd.max(), 50)
            st_fit = 10 ** (log_C + n_exp * np.log10(rd_fit))
            ax_ga.plot(rd_fit, st_fit, 'r--', linewidth=2,
                        label=f'Fit: $\\sigma \\propto \\bar{{\\rho}}^{{{n_exp:.2f}}}$')
            ax_ga.legend(fontsize=11)

        ax_ga.set_xlabel('Relative Density ($\\bar{\\rho}$)', fontsize=12)
        ax_ga.set_ylabel('Compressive Strength (MPa)', fontsize=12)
        ax_ga.set_title('Gibson-Ashby Plot', fontsize=13)
        ax_ga.set_xscale('log')
        ax_ga.set_yscale('log')
        ax_ga.grid(True, alpha=0.3, which='both')
    else:
        ax_ga.text(0.5, 0.5, 'Relative density not available',
                    ha='center', va='center', transform=ax_ga.transAxes, fontsize=12)

    # --- Bottom-right: element count histogram ---
    ax_ec = axes[1, 1]
    if n_elements is not None:
        n_bins = max(10, int(n_elements.max() - n_elements.min()) + 1)
        ax_ec.hist(n_elements, bins=n_bins, alpha=0.7, color='steelblue',
                    edgecolor='navy', linewidth=0.5)
        ax_ec.axvline(np.mean(n_elements), color='red', linestyle='--',
                       linewidth=2, label=f'Mean = {np.mean(n_elements):.1f}')
        ax_ec.axvline(np.median(n_elements), color='orange', linestyle='--',
                       linewidth=2, label=f'Median = {np.median(n_elements):.0f}')
        ax_ec.legend(fontsize=11)
        ax_ec.set_xlabel('Number of Truss Elements', fontsize=12)
        ax_ec.set_ylabel('Count', fontsize=12)
        ax_ec.set_title('Element Count Distribution', fontsize=13)
        ax_ec.grid(True, alpha=0.3)
    else:
        ax_ec.text(0.5, 0.5, 'Element count not available',
                    ha='center', va='center', transform=ax_ec.transAxes, fontsize=12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
