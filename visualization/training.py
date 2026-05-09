"""Training visualization: loss curves, learning rate schedules."""

import matplotlib.pyplot as plt
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VIS_DIR


def plot_training_curves(train_losses: list, val_losses: list = None,
                          title: str = "Training Loss", save_path: str = None) -> None:
    """Plot training (and validation) loss curves.

    Args:
        train_losses: list of training losses per epoch
        val_losses: list of validation losses (optional)
        title: plot title
        save_path: path to save figure (None = don't save)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    if val_losses:
        ax.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_gan_losses(g_losses: list, d_losses: list,
                     save_path: str = None, extra_losses: dict = None) -> None:
    """Plot GAN training losses (generator and discriminator).

    Args:
        g_losses: generator losses
        d_losses: discriminator losses
        save_path: path to save figure
        extra_losses: optional dict of name -> loss_list for constraint losses
    """
    has_extra = extra_losses and any(len(v) > 0 for v in extra_losses.values())
    n_plots = 1 + int(has_extra)
    fig, axes = plt.subplots(1, n_plots, figsize=(10 * n_plots, 6))
    if n_plots == 1:
        axes = [axes]
    epochs = range(1, len(g_losses) + 1)

    # Main G/D losses
    ax = axes[0]
    ax.plot(epochs, g_losses, 'b-', label='Generator Loss', linewidth=2)
    ax.plot(epochs, d_losses, 'r-', label='Discriminator Loss', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('GAN Training Losses', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Constraint losses
    if has_extra:
        ax = axes[1]
        colors = ['green', 'orange', 'purple', 'brown', 'pink']
        for i, (name, losses) in enumerate(extra_losses.items()):
            if len(losses) > 0:
                ax.plot(epochs, losses, color=colors[i % len(colors)],
                        label=name, linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Constraint Losses', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_all_training_curves(histories: dict, save_dir: str = None) -> None:
    """Plot training curves for multiple models.

    Args:
        histories: dict mapping model_name -> {'train_losses': [...], 'val_losses': [...]}
        save_dir: directory to save figures
    """
    for name, hist in histories.items():
        save_path = os.path.join(save_dir, f"{name}_loss.png") if save_dir else None
        if 'g_losses' in hist and 'd_losses' in hist:
            # Collect constraint losses for CGAN
            extra = {}
            for key in ['strength_losses', 'density_losses', 'connectivity_losses',
                         'fm_losses', 'clamp_losses']:
                if key in hist and len(hist[key]) > 0:
                    extra[key.replace('_losses', '')] = hist[key]
            plot_gan_losses(hist['g_losses'], hist['d_losses'], save_path,
                            extra_losses=extra if extra else None)
        else:
            plot_training_curves(
                hist.get('train_losses', []),
                hist.get('val_losses'),
                title=f"{name} Training Loss",
                save_path=save_path
            )
