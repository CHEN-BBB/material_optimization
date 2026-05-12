"""Conditional GAN (CGAN) for inverse lattice design.

WGAN-GP variant for training stability.
Generator: (noise + target properties) -> binary fingerprint
Discriminator: (fingerprint + properties) -> real/fake score
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import (DEVICE, N_ELEMENTS, LATENT_DIM, BATCH_SIZE,
                     N_EPOCHS, MODEL_DIR, CGAN_LR)
from models.inverse.physics_loss import PhysicsLoss


class Generator(nn.Module):
    """Generator: maps (noise, target_properties) to fingerprint."""

    def __init__(self, latent_dim: int = LATENT_DIM, n_properties: int = 2):
        super().__init__()
        input_dim = latent_dim + n_properties

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, N_ELEMENTS),
            nn.Sigmoid()  # output in [0, 1]
        )

    def forward(self, z, properties):
        x = torch.cat([z, properties], dim=1)
        return self.network(x)


class Discriminator(nn.Module):
    """Discriminator: maps (fingerprint, properties) to scalar score."""

    def __init__(self, n_properties: int = 2):
        super().__init__()
        input_dim = N_ELEMENTS + n_properties

        self.fc1 = nn.Linear(input_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(0.3)

    def forward(self, fingerprint, properties, return_features=False):
        x = torch.cat([fingerprint, properties], dim=1)
        h = self.leaky_relu(self.fc1(x))
        h = self.leaky_relu(self.dropout(h))
        h = self.leaky_relu(self.fc2(h))
        h = self.leaky_relu(self.dropout(h))
        h = self.leaky_relu(self.fc3(h))
        features = h
        h = self.dropout(h)
        out = self.fc4(h)
        if return_features:
            return out, features
        return out


def gradient_penalty(D, real_data, fake_data, properties):
    """Compute gradient penalty for WGAN-GP."""
    batch_size = real_data.size(0)
    alpha = torch.rand(batch_size, 1, device=DEVICE)
    alpha = alpha.expand_as(real_data)

    interpolated = alpha * real_data + (1 - alpha) * fake_data
    interpolated.requires_grad_(True)

    d_interpolated = D(interpolated, properties)

    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = ((gradient_norm - 1) ** 2).mean()
    return penalty


class CGANTrainer:
    """Training and inference for CGAN."""

    def __init__(self, latent_dim: int = LATENT_DIM, lr: float = CGAN_LR,
                 mlp_path: str = None,
                 strength_weight: float = 1.0,
                 density_weight: float = 1.0,
                 connectivity_weight: float = 1.0):
        self.latent_dim = latent_dim
        self.strength_weight = strength_weight
        self.density_weight = density_weight
        self.connectivity_weight = connectivity_weight

        self.G = Generator(latent_dim).to(DEVICE)
        self.D = Discriminator().to(DEVICE)
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))

        self.physics = PhysicsLoss(mlp_path=mlp_path)

        # Loss logging
        self.g_losses = []
        self.d_losses = []
        self.strength_losses = []
        self.density_losses = []
        self.connectivity_losses = []

    def train_step(self, real_fp: torch.Tensor, properties: torch.Tensor,
                    n_critic: int = 5, gp_weight: float = 10.0,
                    feature_match_weight: float = 10.0,
                    noise_std: float = 0.1) -> tuple:
        """One training step (D update n_critic times, then G once)."""
        batch_size = real_fp.size(0)

        # Train Discriminator (with noise injection for stability)
        d_loss_total = 0.0
        for _ in range(n_critic):
            self.opt_D.zero_grad()

            z = torch.randn(batch_size, self.latent_dim, device=DEVICE)
            fake_fp = self.G(z, properties).detach()

            # Add noise to inputs for training stability
            real_noisy = real_fp + noise_std * torch.randn_like(real_fp)
            fake_noisy = fake_fp + noise_std * torch.randn_like(fake_fp)

            d_real = self.D(real_noisy, properties).mean()
            d_fake = self.D(fake_noisy, properties).mean()
            gp = gradient_penalty(self.D, real_fp, fake_fp, properties)

            d_loss = d_fake - d_real + gp_weight * gp
            d_loss.backward()
            self.opt_D.step()
            d_loss_total += d_loss.item()

        # Train Generator
        self.opt_G.zero_grad()
        z = torch.randn(batch_size, self.latent_dim, device=DEVICE)
        fake_fp = self.G(z, properties)

        # Adversarial loss
        d_fake_score, d_fake_features = self.D(fake_fp, properties, return_features=True)
        adv_loss = -d_fake_score.mean()
        g_loss = adv_loss
        loss_components = {'adv': adv_loss.item()}

        # Feature matching loss (fights mode collapse)
        with torch.no_grad():
            _, d_real_features = self.D(real_fp, properties, return_features=True)
        fm_loss = F.mse_loss(d_fake_features, d_real_features)
        g_loss = g_loss + feature_match_weight * fm_loss
        loss_components['feature_match'] = fm_loss.item()

        # Physics constraint losses
        phys_loss, phys_components = self.physics.compute(
            fake_fp, properties,
            strength_weight=self.strength_weight,
            density_weight=self.density_weight,
            connectivity_weight=self.connectivity_weight,
            clamp_weight=2.0,
        )
        g_loss = g_loss + phys_loss
        loss_components.update(phys_components)

        g_loss.backward()
        self.opt_G.step()

        return d_loss_total / n_critic, loss_components

    def fit(self, fingerprints: np.ndarray, properties: np.ndarray,
            n_epochs: int = N_EPOCHS, verbose: bool = True) -> dict:
        """Train the CGAN.

        Args:
            fingerprints: (n_samples, N_ELEMENTS) binary array
            properties: (n_samples, 2) [mass, strength]
            n_epochs: number of training epochs
            verbose: print progress
        """
        fp_tensor = torch.FloatTensor(fingerprints).to(DEVICE)
        prop_tensor = torch.FloatTensor(properties).to(DEVICE)
        n = len(fingerprints)

        # Additional loss tracking lists
        self.fm_losses = []
        self.clamp_losses = []

        for epoch in range(n_epochs):
            indices = torch.randperm(n)
            d_loss_epoch = 0.0
            g_loss_epoch = 0.0
            strength_loss_epoch = 0.0
            density_loss_epoch = 0.0
            connectivity_loss_epoch = 0.0
            fm_loss_epoch = 0.0
            clamp_loss_epoch = 0.0
            n_batches = 0

            for start in range(0, n, BATCH_SIZE):
                batch_idx = indices[start:start + BATCH_SIZE]
                real_fp = fp_tensor[batch_idx]
                prop = prop_tensor[batch_idx]

                d_loss, g_components = self.train_step(real_fp, prop)
                d_loss_epoch += d_loss
                g_loss_epoch += g_components['adv']
                strength_loss_epoch += g_components.get('strength', 0.0)
                density_loss_epoch += g_components.get('density', 0.0)
                connectivity_loss_epoch += g_components.get('connectivity', 0.0)
                fm_loss_epoch += g_components.get('feature_match', 0.0)
                clamp_loss_epoch += g_components.get('clamp', 0.0)
                n_batches += 1

            self.d_losses.append(d_loss_epoch / n_batches)
            self.g_losses.append(g_loss_epoch / n_batches)
            self.strength_losses.append(strength_loss_epoch / n_batches)
            self.density_losses.append(density_loss_epoch / n_batches)
            self.connectivity_losses.append(connectivity_loss_epoch / n_batches)
            self.fm_losses.append(fm_loss_epoch / n_batches)
            self.clamp_losses.append(clamp_loss_epoch / n_batches)

            if verbose and (epoch + 1) % 20 == 0:
                msg = (f"  Epoch {epoch+1}/{n_epochs} | "
                       f"D: {self.d_losses[-1]:.4f} | G: {self.g_losses[-1]:.4f}")
                if self.strength_weight > 0:
                    msg += f" | Str: {self.strength_losses[-1]:.4f}"
                if self.density_weight > 0:
                    msg += f" | Den: {self.density_losses[-1]:.4f}"
                if self.connectivity_weight > 0:
                    msg += f" | Con: {self.connectivity_losses[-1]:.4f}"
                msg += f" | FM: {self.fm_losses[-1]:.4f} | Clamp: {self.clamp_losses[-1]:.4f}"
                print(msg)

        return {
            'd_losses': self.d_losses,
            'g_losses': self.g_losses,
            'strength_losses': self.strength_losses,
            'density_losses': self.density_losses,
            'connectivity_losses': self.connectivity_losses,
            'fm_losses': self.fm_losses,
            'clamp_losses': self.clamp_losses,
        }

    @torch.no_grad()
    def generate(self, target_properties: np.ndarray,
                  threshold: float = 0.5) -> np.ndarray:
        """Generate lattice fingerprints for target properties.

        Args:
            target_properties: (n_samples, 2) [mass, strength]
            threshold: binarization threshold

        Returns:
            fingerprints: (n_samples, N_ELEMENTS) binary array
        """
        self.G.eval()
        n = len(target_properties)
        z = torch.randn(n, self.latent_dim, device=DEVICE)
        prop = torch.FloatTensor(target_properties).to(DEVICE)
        fake_fp = self.G(z, prop).cpu().numpy()
        return (fake_fp > threshold).astype(np.float32)

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "cgan.pt")
        torch.save({'G': self.G.state_dict(), 'D': self.D.state_dict()}, path)

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "cgan.pt")
        ckpt = torch.load(path, map_location=DEVICE)
        self.G.load_state_dict(ckpt['G'])
        self.D.load_state_dict(ckpt['D'])
