"""Evaluation visualizations for generated lattice designs."""

import matplotlib.pyplot as plt
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_condition_error(predicted, targets, model_name, save_path=None):
    """Scatter plots of predicted vs target properties."""
    if predicted is None or len(predicted) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    names = ['Mass (kg)', 'Compressive Strength (MPa)']

    for i, (ax, name) in enumerate(zip(axes, names)):
        pred = predicted[:, i]

        if targets is not None:
            tgt = targets[:, i]
            ax.scatter(tgt, pred, alpha=0.5, s=20, c='steelblue')

            lo = min(tgt.min(), pred.min())
            hi = max(tgt.max(), pred.max())
            ax.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label='Perfect')

            mae_val = np.mean(np.abs(pred - tgt))
            rmse_val = np.sqrt(np.mean((pred - tgt) ** 2))
            ax.annotate(f'MAE = {mae_val:.4f}\nRMSE = {rmse_val:.4f}',
                        xy=(0.05, 0.95), xycoords='axes fraction', fontsize=11,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax.set_xlabel(f'Target {name}', fontsize=12)
        else:
            ax.hist(pred, bins=30, alpha=0.7, color='steelblue')
            ax.set_xlabel(f'Predicted {name}', fontsize=12)

        ax.set_ylabel(f'Predicted {name}', fontsize=12)
        ax.set_title(f'{model_name}: {name}', fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_diversity(jaccard_dists, hamming_dists, element_counts, model_name, save_path=None):
    """2x2 plot: Jaccard histogram, Hamming histogram, element count, stats."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Jaccard distance histogram
    ax = axes[0, 0]
    if len(jaccard_dists) > 0:
        ax.hist(jaccard_dists, bins=20, alpha=0.7, color='steelblue', edgecolor='navy')
        ax.axvline(np.mean(jaccard_dists), color='red', linestyle='--',
                   label=f'Mean={np.mean(jaccard_dists):.3f}')
        ax.axvline(np.median(jaccard_dists), color='orange', linestyle='--',
                   label=f'Median={np.median(jaccard_dists):.3f}')
        ax.legend(fontsize=10)
    ax.set_xlabel('Jaccard Distance', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Pairwise Jaccard Distance', fontsize=13)
    ax.grid(True, alpha=0.3)

    # Hamming distance histogram
    ax = axes[0, 1]
    if len(hamming_dists) > 0:
        ax.hist(hamming_dists, bins=20, alpha=0.7, color='steelblue', edgecolor='navy')
        ax.axvline(np.mean(hamming_dists), color='red', linestyle='--',
                   label=f'Mean={np.mean(hamming_dists):.1f}')
        ax.legend(fontsize=10)
    ax.set_xlabel('Hamming Distance', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Pairwise Hamming Distance', fontsize=13)
    ax.grid(True, alpha=0.3)

    # Element count distribution
    ax = axes[1, 0]
    if len(element_counts) > 0:
        ax.hist(element_counts, bins=max(10, int(element_counts.max() - element_counts.min()) + 1),
                alpha=0.7, color='steelblue', edgecolor='navy')
        ax.axvline(np.mean(element_counts), color='red', linestyle='--',
                   label=f'Mean={np.mean(element_counts):.1f}')
        ax.legend(fontsize=10)
    ax.set_xlabel('Number of Active Elements', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Element Count Distribution', fontsize=13)
    ax.grid(True, alpha=0.3)

    # Stats text
    ax = axes[1, 1]
    ax.axis('off')
    stats_text = (
        f"Diversity Statistics\n"
        f"{'─' * 30}\n"
        f"Jaccard dist:  mean={np.mean(jaccard_dists):.3f}\n"
        f"               std={np.std(jaccard_dists):.3f}\n"
        f"Hamming dist:  mean={np.mean(hamming_dists):.1f}\n"
        f"               std={np.std(hamming_dists):.1f}\n"
        f"Element count: mean={np.mean(element_counts):.1f}\n"
        f"               std={np.std(element_counts):.1f}\n"
    )
    ax.text(0.1, 0.5, stats_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.suptitle(f'{model_name} - Diversity', fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_feasibility(fea, model_name, save_path=None):
    """Validity stacked bar + Maxwell pie chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Validity stacked bar
    ax = axes[0]
    categories = ['Valid', 'Connectivity\nFail', 'Isolated\nFail', 'Empty']
    counts = [fea['n_valid'], fea['n_connectivity_fail'],
              fea['n_isolated_fail'], fea['n_empty']]
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#95a5a6']

    bottom = 0
    for cat, count, color in zip(categories, counts, colors):
        if count > 0:
            ax.bar('Designs', count, bottom=bottom, color=color, label=f'{cat} ({count})')
            bottom += count

    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Validity: {fea["n_valid"]}/{fea["n_total"]} ({fea["validity_rate"]:.0%})',
                 fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # Maxwell classification pie
    ax = axes[1]
    mw_counts = [fea['n_stretching'],fea['n_bending'],fea['n_just_rigid']]
    mw_labels = ['Stretching', 'Bending', 'Rigid']
    mw_colors = ['#3498db', '#e74c3c', '#2ecc71']
    mw_filtered = [(c, l, co) for c, l, co in zip(mw_counts, mw_labels, mw_colors) if c > 0]

    if mw_filtered:
        counts_f, labels_f, colors_f = zip(*mw_filtered)
        ax.pie(counts_f, labels=labels_f, colors=colors_f, autopct='%1.0f%%',
               startangle=90, textprops={'fontsize': 11})
    ax.set_title('Maxwell Classification', fontsize=13)

    plt.suptitle(f'{model_name} - Feasibility', fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_generalization(gen_results, save_path=None):
    """Grouped bars: MAE and validity by condition across models."""
    if not gen_results:
        return

    conditions = []
    model_names = set()
    for cond in gen_results:
        mass, strength = cond['target']
        label = f'm={mass:.4f}\ns={strength:.1f}'
        conditions.append(label)
        model_names.update(cond['models'].keys())

    model_names = sorted(model_names)
    n_cond = len(conditions)
    n_models = len(model_names)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    x = np.arange(n_cond)
    width = 0.8 / max(n_models, 1)
    model_colors = {'CGAN': '#3498db', 'CVAE': '#e74c3c', 'Diffusion': '#2ecc71'}

    # MAE by condition
    ax = axes[0]
    for j, mname in enumerate(model_names):
        maes = []
        for cond in gen_results:
            if mname in cond['models']:
                maes.append(cond['models'][mname]['condition_error']['mae_strength'])
            else:
                maes.append(0)
        offset = (j - n_models / 2 + 0.5) * width
        ax.bar(x + offset, maes, width, label=mname,
               color=model_colors.get(mname, 'gray'))
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9)
    ax.set_ylabel('MAE Strength (MPa)', fontsize=12)
    ax.set_title('Strength MAE by Condition', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # Validity by condition
    ax = axes[1]
    for j, mname in enumerate(model_names):
        vals = []
        for cond in gen_results:
            if mname in cond['models']:
                vals.append(cond['models'][mname]['feasibility']['validity_rate'])
            else:
                vals.append(0)
        offset = (j - n_models / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=mname,
               color=model_colors.get(mname, 'gray'))
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9)
    ax.set_ylabel('Validity Rate', fontsize=12)
    ax.set_title('Validity Rate by Condition', fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Generalization Across Target Conditions', fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_pareto_with_generated(train_masses, train_strengths,
                                generated_dict, target, save_path=None):
    """Pareto front with generated designs overlaid."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Training data
    ax.scatter(train_masses, train_strengths, alpha=0.2, s=10, c='gray', label='Training Data')

    # Generated designs per model
    model_colors = {'CGAN': '#e74c3c', 'CVAE': '#3498db', 'Diffusion': '#2ecc71'}
    model_markers = {'CGAN': '*', 'CVAE': 'D', 'Diffusion': '^'}
    for mname, props in generated_dict.items():
        if props is not None and len(props) > 0:
            mass_pred = props[:, 0]
            strength_pred = props[:, 1]
            ax.scatter(mass_pred, strength_pred, alpha=0.6, s=40,
                       c=model_colors.get(mname, 'red'),
                       marker=model_markers.get(mname, 'o'),
                       label=f'{mname} Generated')

    # Target point
    if target is not None:
        ax.scatter(target[0, 0], target[0, 1], c='red', marker='*', s=200,
                   zorder=5, label='Target')

    # Pareto front from training data
    all_pts = np.column_stack([train_masses, train_strengths])
    sorted_idx = np.argsort(all_pts[:, 0])
    sorted_pts = all_pts[sorted_idx]
    pareto = [sorted_pts[0]]
    for p in sorted_pts[1:]:
        if p[1] > pareto[-1][1]:
            pareto.append(p)
    pareto = np.array(pareto)
    ax.plot(pareto[:, 0], pareto[:, 1], 'g--', linewidth=1.5, alpha=0.5, label='Pareto Front')

    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Compressive Strength (MPa)', fontsize=12)
    ax.set_title('Pareto Front with Generated Designs', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
