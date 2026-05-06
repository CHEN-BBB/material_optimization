"""Conditional GAN (CGAN) for inverse lattice design.

WGAN-GP variant for training stability.
Generator: (noise + target properties) -> binary fingerprint
Discriminator: (fingerprint + properties) -> real/fake score
"""

import torch
import torch.nn as nn
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DEVICE, N_ELEMENTS, LATENT_DIM, BATCH_SIZE, LEARNING_RATE, N_EPOCHS, MODEL_DIR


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

        self.network = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1)  # no sigmoid for WGAN
        )

    def forward(self, fingerprint, properties):
        x = torch.cat([fingerprint, properties], dim=1)
        return self.network(x)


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

    def __init__(self, latent_dim: int = LATENT_DIM, lr: float = 1e-4):
        self.latent_dim = latent_dim
        self.G = Generator(latent_dim).to(DEVICE)
        self.D = Discriminator().to(DEVICE)
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))

        self.g_losses = []
        self.d_losses = []

    def train_step(self, real_fp: torch.Tensor, properties: torch.Tensor,
                    n_critic: int = 5, gp_weight: float = 10.0) -> tuple:
        """One training step (D update n_critic times, then G once)."""
        batch_size = real_fp.size(0)

        # Train Discriminator
        d_loss_total = 0.0
        for _ in range(n_critic):
            self.opt_D.zero_grad()

            z = torch.randn(batch_size, self.latent_dim, device=DEVICE)
            fake_fp = self.G(z, properties).detach()

            d_real = self.D(real_fp, properties).mean()
            d_fake = self.D(fake_fp, properties).mean()
            gp = gradient_penalty(self.D, real_fp, fake_fp, properties)

            d_loss = d_fake - d_real + gp_weight * gp
            d_loss.backward()
            self.opt_D.step()
            d_loss_total += d_loss.item()

        # Train Generator
        self.opt_G.zero_grad()
        z = torch.randn(batch_size, self.latent_dim, device=DEVICE)
        fake_fp = self.G(z, properties)
        g_loss = -self.D(fake_fp, properties).mean()
        g_loss.backward()
        self.opt_G.step()

        return d_loss_total / n_critic, g_loss.item()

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

        for epoch in range(n_epochs):
            indices = torch.randperm(n)
            d_loss_epoch = 0.0
            g_loss_epoch = 0.0
            n_batches = 0

            for start in range(0, n, BATCH_SIZE):
                batch_idx = indices[start:start + BATCH_SIZE]
                real_fp = fp_tensor[batch_idx]
                prop = prop_tensor[batch_idx]

                d_loss, g_loss = self.train_step(real_fp, prop)
                d_loss_epoch += d_loss
                g_loss_epoch += g_loss
                n_batches += 1

            self.d_losses.append(d_loss_epoch / n_batches)
            self.g_losses.append(g_loss_epoch / n_batches)

            if verbose and (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs} | "
                      f"D Loss: {self.d_losses[-1]:.4f} | G Loss: {self.g_losses[-1]:.4f}")

        return {'d_losses': self.d_losses, 'g_losses': self.g_losses}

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
