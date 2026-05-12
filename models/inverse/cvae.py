"""Conditional VAE (CVAE) for inverse lattice design.

Encoder: (fingerprint, properties) -> latent distribution (mu, logvar)
Decoder: (z, properties) -> reconstructed fingerprint
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DEVICE, N_ELEMENTS, LATENT_DIM, BATCH_SIZE, LEARNING_RATE, N_EPOCHS, MODEL_DIR
from models.inverse.physics_loss import PhysicsLoss


class CVAEEncoder(nn.Module):
    """Encoder: (fingerprint, properties) -> (mu, logvar)."""

    def __init__(self, latent_dim: int = LATENT_DIM, n_properties: int = 2):
        super().__init__()
        input_dim = N_ELEMENTS + n_properties

        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, fingerprint, properties):
        x = torch.cat([fingerprint, properties], dim=1)
        h = self.network(x)
        return self.fc_mu(h), self.fc_logvar(h)


class CVAEDecoder(nn.Module):
    """Decoder: (z, properties) -> fingerprint."""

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
            nn.Sigmoid()
        )

    def forward(self, z, properties):
        x = torch.cat([z, properties], dim=1)
        return self.network(x)


class CVAE(nn.Module):
    """Conditional Variational Autoencoder."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.encoder = CVAEEncoder(latent_dim)
        self.decoder = CVAEDecoder(latent_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, logvar):
        """Reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, fingerprint, properties):
        mu, logvar = self.encoder(fingerprint, properties)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z, properties)
        return recon, mu, logvar

    def generate(self, properties, n_samples: int = 1):
        """Generate fingerprints conditioned on properties."""
        if n_samples > 1:
            properties = properties.repeat(n_samples, 1)
        z = torch.randn(len(properties), self.latent_dim, device=properties.device)
        return self.decoder(z, properties)


def cvae_loss(recon, target, mu, logvar, beta: float = 1.0):
    """CVAE loss = reconstruction (BCE) + beta * KL divergence."""
    # Binary cross-entropy for reconstruction
    bce = F.binary_cross_entropy(recon, target, reduction='sum')
    # KL divergence
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return bce + beta * kl, bce, kl


class CVAETrainer:
    """Training and inference for CVAE."""

    def __init__(self, latent_dim: int = LATENT_DIM, lr: float = LEARNING_RATE,
                 beta: float = 1.0, mlp_path: str = None,
                 strength_weight: float = 0.0, density_weight: float = 0.0,
                 connectivity_weight: float = 0.0):
        self.model = CVAE(latent_dim).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.beta = beta
        self.strength_weight = strength_weight
        self.density_weight = density_weight
        self.connectivity_weight = connectivity_weight
        self.physics = PhysicsLoss(mlp_path=mlp_path)
        self.train_losses = []
        self.val_losses = []

    def train_epoch(self, fp: torch.Tensor, prop: torch.Tensor) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        n = len(fp)
        indices = torch.randperm(n)

        for start in range(0, n, BATCH_SIZE):
            batch_idx = indices[start:start + BATCH_SIZE]
            recon, mu, logvar = self.model(fp[batch_idx], prop[batch_idx])
            loss, _, _ = cvae_loss(recon, fp[batch_idx], mu, logvar, self.beta)

            # Add physics constraint losses
            phys_loss, _ = self.physics.compute(
                recon, prop[batch_idx],
                strength_weight=self.strength_weight,
                density_weight=self.density_weight,
                connectivity_weight=self.connectivity_weight,
            )
            loss = loss + phys_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    @torch.no_grad()
    def evaluate(self, fp: torch.Tensor, prop: torch.Tensor) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(fp), BATCH_SIZE):
            batch_fp = fp[start:start + BATCH_SIZE]
            batch_prop = prop[start:start + BATCH_SIZE]
            recon, mu, logvar = self.model(batch_fp, batch_prop)
            loss, _, _ = cvae_loss(recon, batch_fp, mu, logvar, self.beta)
            phys_loss, _ = self.physics.compute(
                recon, batch_prop,
                strength_weight=self.strength_weight,
                density_weight=self.density_weight,
                connectivity_weight=self.connectivity_weight,
            )
            loss = loss + phys_loss
            total_loss += loss.item()
            n_batches += 1
        return total_loss / n_batches

    def fit(self, fingerprints: np.ndarray, properties: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            n_epochs: int = N_EPOCHS, verbose: bool = True) -> dict:
        """Train the CVAE."""
        fp_t = torch.FloatTensor(fingerprints).to(DEVICE)
        prop_t = torch.FloatTensor(properties).to(DEVICE)

        val_fp_t = torch.FloatTensor(X_val).to(DEVICE) if X_val is not None else None
        val_prop_t = torch.FloatTensor(y_val).to(DEVICE) if y_val is not None else None

        best_val = float('inf')
        best_state = None

        for epoch in range(n_epochs):
            train_loss = self.train_epoch(fp_t, prop_t)
            self.train_losses.append(train_loss)

            if val_fp_t is not None:
                val_loss = self.evaluate(val_fp_t, val_prop_t)
                self.val_losses.append(val_loss)

                if val_loss < best_val:
                    best_val = val_loss
                    best_state = self.model.state_dict().copy()
            else:
                best_state = self.model.state_dict().copy()

            if verbose and (epoch + 1) % 20 == 0:
                val_str = f" | Val Loss: {self.val_losses[-1]:.2f}" if self.val_losses else ""
                print(f"  Epoch {epoch+1}/{n_epochs} | Train Loss: {train_loss:.2f}{val_str}")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {'train_losses': self.train_losses, 'val_losses': self.val_losses}

    @torch.no_grad()
    def generate(self, target_properties: np.ndarray,
                  threshold: float = 0.5) -> np.ndarray:
        """Generate fingerprints for target properties."""
        self.model.eval()
        prop_t = torch.FloatTensor(target_properties).to(DEVICE)
        recon = self.model.generate(prop_t).cpu().numpy()
        return (recon > threshold).astype(np.float32)

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "cvae.pt")
        torch.save(self.model.state_dict(), path)

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "cvae.pt")
        self.model.load_state_dict(torch.load(path, map_location=DEVICE))
