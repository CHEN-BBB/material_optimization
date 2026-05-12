"""Shared physics constraint losses for inverse generative models.

Provides differentiable losses that encourage generated fingerprints
to satisfy physical constraints (strength, density, connectivity).
"""

import math
import torch
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DEVICE, N_ELEMENTS, TRUSS_DIAMETER, DENSITY
from data.rve import ELEMENT_LENGTHS, N_VERTICES
from data.fingerprint import _VERT_TO_ELEM


def load_frozen_mlp(path: str):
    """Load pre-trained forward MLP and return (mlp, y_mean, y_std), all frozen."""
    from models.forward.mlp import MLPRegressor
    checkpoint = torch.load(path, map_location=DEVICE)
    mlp = MLPRegressor().to(DEVICE)
    mlp.load_state_dict(checkpoint['model_state'])
    mlp.eval()
    for param in mlp.parameters():
        param.requires_grad = False
    return mlp, torch.FloatTensor(checkpoint['y_mean']).to(DEVICE), \
           torch.FloatTensor(checkpoint['y_std']).to(DEVICE)


def build_degree_matrix() -> torch.Tensor:
    """Build vertex-element incidence matrix (N_VERTICES, N_ELEMENTS)."""
    D_mat = torch.zeros(N_VERTICES, N_ELEMENTS, dtype=torch.float32)
    for v in range(N_VERTICES):
        for e in _VERT_TO_ELEM[v]:
            D_mat[v, e] = 1.0
    return D_mat.to(DEVICE)


def build_element_lengths() -> torch.Tensor:
    """Return element lengths as a tensor (N_ELEMENTS,)."""
    return torch.FloatTensor(ELEMENT_LENGTHS).to(DEVICE)


def strength_loss(fake_fp: torch.Tensor, properties: torch.Tensor,
                  frozen_mlp, mlp_y_mean, mlp_y_std) -> torch.Tensor:
    """MSE between MLP-predicted strength and target strength."""
    props_norm = (properties - mlp_y_mean) / mlp_y_std
    pred_norm = frozen_mlp(fake_fp)
    return F.mse_loss(pred_norm[:, 1], props_norm[:, 1])


def density_loss(fake_fp: torch.Tensor, properties: torch.Tensor,
                 element_lengths: torch.Tensor) -> torch.Tensor:
    """Relative L1 between generated total element length and target length."""
    mass_scale = math.pi / 4 * TRUSS_DIAMETER ** 2 * DENSITY
    target_length = properties[:, 0] / mass_scale
    mass_proxy = fake_fp @ element_lengths
    return F.l1_loss(mass_proxy, target_length) / (target_length.abs().mean() + 1e-8)


def connectivity_loss(fake_fp: torch.Tensor,
                      degree_matrix: torch.Tensor) -> torch.Tensor:
    """Squared hinge penalty on soft vertex degrees."""
    degrees = fake_fp @ degree_matrix.T
    penalty = F.relu(1.0 - degrees)
    return (penalty ** 2).mean()


def element_count_clamp(fake_fp: torch.Tensor,
                        lo: float = 5.0, hi: float = 60.0) -> torch.Tensor:
    """Soft clamp penalty on element count."""
    n_el = fake_fp.sum(dim=1)
    return F.relu(lo - n_el).mean() + F.relu(n_el - hi).mean()


class PhysicsLoss:
    """Container for physics constraint losses with pre-computed resources."""

    def __init__(self, mlp_path: str = None):
        # Strength: frozen MLP
        if mlp_path is not None:
            self.frozen_mlp, self.mlp_y_mean, self.mlp_y_std = load_frozen_mlp(mlp_path)
        else:
            self.frozen_mlp = None

        # Density & connectivity: pre-computed tensors
        self.element_lengths = build_element_lengths()
        self.degree_matrix = build_degree_matrix()

    def compute(self, fake_fp: torch.Tensor, properties: torch.Tensor,
                strength_weight: float = 0.0, density_weight: float = 0.0,
                connectivity_weight: float = 0.0,
                clamp_weight: float = 0.0) -> tuple:
        """Compute weighted sum of physics losses.

        Returns:
            total_loss, dict of individual loss values
        """
        total = torch.tensor(0.0, device=DEVICE)
        components = {}

        if strength_weight > 0 and self.frozen_mlp is not None:
            s = strength_loss(fake_fp, properties,
                              self.frozen_mlp, self.mlp_y_mean, self.mlp_y_std)
            total = total + strength_weight * s
            components['strength'] = s.item()

        if density_weight > 0:
            d = density_loss(fake_fp, properties, self.element_lengths)
            total = total + density_weight * d
            components['density'] = d.item()

        if connectivity_weight > 0:
            c = connectivity_loss(fake_fp, self.degree_matrix)
            total = total + connectivity_weight * c
            components['connectivity'] = c.item()

        if clamp_weight > 0:
            cl = element_count_clamp(fake_fp)
            total = total + clamp_weight * cl
            components['clamp'] = cl.item()

        return total, components
