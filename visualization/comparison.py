"""Model comparison visualization."""

import matplotlib.pyplot as plt
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VIS_DIR


def plot_model_comparison(metrics: dict, save_path: str = None) -> None:
    """Bar chart comparing metrics across models.

    Args:
        metrics: dict mapping model_name -> {'mass': {'r2', 'mae', 'rmse'}, ...}
        save_path: path to save figure
    """
    model_names = list(metrics.keys())
    target_names = list(metrics[model_names[0]].keys())
    metric_names = ['r2', 'mae', 'rmse']

    fig, axes = plt.subplots(1, len(metric_names), figsize=(5 * len(metric_names), 6))

    for ax, metric_name in zip(axes, metric_names):
        x = np.arange(len(model_names))
        width = 0.35

        for i, target in enumerate(target_names):
            values = [metrics[m][target][metric_name] for m in model_names]
            bars = ax.bar(x + i * width, values, width, label=target)

        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel(metric_name.upper(), fontsize=12)
        ax.set_title(f'{metric_name.upper()} Comparison', fontsize=13)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(model_names, rotation=15)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_inverse_model_comparison(generated_fps: dict,
                                    valid_ratios: dict = None,
                                    save_path: str = None) -> None:
    """Compare inverse model outputs.

    Args:
        generated_fps: dict mapping model_name -> (n, N_ELEMENTS) fingerprints
        valid_ratios: dict mapping model_name -> fraction of valid designs
        save_path: path to save figure
    """
    model_names = list(generated_fps.keys())
    n_elements_per_design = {name: np.sum(fp, axis=1).mean()
                             for name, fp in generated_fps.items()}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Average number of elements per design
    ax = axes[0]
    names = list(n_elements_per_design.keys())
    values = list(n_elements_per_design.values())
    ax.bar(names, values, color=['steelblue', 'coral', 'seagreen'][:len(names)])
    ax.set_ylabel('Avg. Active Elements', fontsize=12)
    ax.set_title('Average Elements per Generated Design', fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')

    # Valid design ratio
    if valid_ratios:
        ax = axes[1]
        names = list(valid_ratios.keys())
        values = list(valid_ratios.values())
        ax.bar(names, values, color=['steelblue', 'coral', 'seagreen'][:len(names)])
        ax.set_ylabel('Valid Design Ratio', fontsize=12)
        ax.set_title('Fraction of Valid Generated Designs', fontsize=13)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_force_displacement(force_disp: list, title: str = "Compression Test",
                             save_path: str = None) -> None:
    """Plot force-displacement curve from compression test.

    Args:
        force_disp: list of (displacement, force) tuples
        title: plot title
        save_path: path to save figure
    """
    if not force_disp:
        print("No force-displacement data to plot.")
        return

    disp = [p[0] for p in force_disp]
    force = [p[1] for p in force_disp]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(disp, force, 'b-o', linewidth=2, markersize=4)
    ax.set_xlabel('Displacement (mm)', fontsize=12)
    ax.set_ylabel('Reaction Force (N)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
