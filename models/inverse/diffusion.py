"""Conditional Diffusion Model (DDPM) for inverse lattice design.

Discrete diffusion on binary fingerprint vectors, conditioned on target properties.
Uses a 1D U-Net backbone adapted for the fingerprint vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DEVICE, N_ELEMENTS, LATENT_DIM, BATCH_SIZE, LEARNING_RATE, N_EPOCHS, MODEL_DIR
from models.inverse.physics_loss import PhysicsLoss


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embedding for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResBlock1D(nn.Module):
    """Residual block with timestep and condition embedding."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int,
                 cond_dim: int):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_channels),
        )
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb, c_emb):
        h = self.block1(x)
        # Add timestep and condition embeddings
        h = h + self.time_mlp(t_emb)[:, :, None] + self.cond_mlp(c_emb)[:, :, None]
        h = self.block2(h)
        return h + self.skip(x)


class ConditionalUNet1D(nn.Module):
    """1D U-Net for diffusion on fingerprint vectors."""

    def __init__(self, input_dim: int = N_ELEMENTS, time_dim: int = 128,
                 cond_dim: int = 64, n_properties: int = 2):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.cond_embed = nn.Sequential(
            nn.Linear(n_properties, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # Encoder (downsampling)
        self.init_conv = nn.Conv1d(1, 64, 3, padding=1)
        self.down1 = ResBlock1D(64, 128, time_dim, cond_dim)
        self.down2 = ResBlock1D(128, 256, time_dim, cond_dim)
        self.pool = nn.AvgPool1d(2)

        # Bottleneck
        self.mid = ResBlock1D(256, 256, time_dim, cond_dim)

        # Decoder (upsampling)
        self.up2 = ResBlock1D(256 + 256, 128, time_dim, cond_dim)
        self.up1 = ResBlock1D(128 + 128, 64, time_dim, cond_dim)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        # Output
        self.final = nn.Sequential(
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, 1, 1),
        )

    def forward(self, x, t, properties):
        """
        Args:
            x: (batch, input_dim) noisy fingerprint
            t: (batch,) diffusion timestep
            properties: (batch, n_properties) target properties

        Returns:
            noise_pred: (batch, input_dim) predicted noise
        """
        orig_len = x.shape[1]
        # Pad to multiple of 4 for two levels of pooling/upsampling
        pad_len = (4 - orig_len % 4) % 4
        if pad_len > 0:
            x = F.pad(x, (0, pad_len))

        # Reshape for Conv1d: (batch, 1, input_dim)
        x = x.unsqueeze(1)

        t_emb = self.time_embed(t)
        c_emb = self.cond_embed(properties)

        # Encoder
        x1 = self.init_conv(x)       # (B, 64, L)
        x2 = self.down1(x1, t_emb, c_emb)  # (B, 128, L)
        x2p = self.pool(x2)           # (B, 128, L/2)
        x3 = self.down2(x2p, t_emb, c_emb)  # (B, 256, L/2)
        x3p = self.pool(x3)           # (B, 256, L/4)

        # Bottleneck
        h = self.mid(x3p, t_emb, c_emb)

        # Decoder with skip connections (trim to match skip sizes)
        h = self.upsample(h)           # (B, 256, L/2)
        if h.shape[2] != x3.shape[2]:
            h = h[:, :, :x3.shape[2]]
        h = torch.cat([h, x3], dim=1)  # (B, 512, L/2)
        h = self.up2(h, t_emb, c_emb)  # (B, 128, L/2)
        h = self.upsample(h)           # (B, 128, L)
        if h.shape[2] != x2.shape[2]:
            h = h[:, :, :x2.shape[2]]
        h = torch.cat([h, x2], dim=1)  # (B, 256, L)
        h = self.up1(h, t_emb, c_emb)  # (B, 64, L)

        return self.final(h).squeeze(1)[:, :orig_len]  # (B, orig_len)


class DiffusionScheduler:
    """DDPM noise scheduler."""

    def __init__(self, n_timesteps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 0.02):
        self.n_timesteps = n_timesteps
        self.betas = torch.linspace(beta_start, beta_end, n_timesteps, device=DEVICE)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor) -> tuple:
        """Forward diffusion: add noise to x0 at timestep t."""
        noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alpha_cumprod[t][:, None]
        sqrt_one_minus = self.sqrt_one_minus_alpha_cumprod[t][:, None]
        xt = sqrt_alpha * x0 + sqrt_one_minus * noise
        return xt, noise

    def step(self, model_output: torch.Tensor, t: int,
             x_t: torch.Tensor) -> torch.Tensor:
        """Reverse diffusion: one denoising step."""
        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        alpha_cumprod_t = self.alpha_cumprod[t]

        # Predicted x0
        pred_x0 = (x_t - torch.sqrt(1 - alpha_cumprod_t) * model_output) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        # Direction pointing to x_t
        pred_dir = torch.sqrt(1 - alpha_cumprod_t - beta_t) * model_output

        # x_{t-1}
        x_prev = torch.sqrt(alpha_cumprod_t) * pred_x0 + pred_dir

        if t > 0:
            noise = torch.randn_like(x_t)
            x_prev = x_prev + torch.sqrt(beta_t) * noise

        return x_prev


class DiffusionTrainer:
    """Training and inference for conditional diffusion model."""

    def __init__(self, n_timesteps: int = 1000, lr: float = LEARNING_RATE,
                 mlp_path: str = None,
                 strength_weight: float = 0.0, density_weight: float = 0.0,
                 connectivity_weight: float = 0.0):
        self.model = ConditionalUNet1D().to(DEVICE)
        self.scheduler_noise = DiffusionScheduler(n_timesteps)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.n_timesteps = n_timesteps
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
            x0 = fp[batch_idx] * 2 - 1  # scale to [-1, 1]
            t = torch.randint(0, self.n_timesteps, (len(batch_idx),), device=DEVICE)

            xt, noise = self.scheduler_noise.add_noise(x0, t)
            noise_pred = self.model(xt, t, prop[batch_idx])
            loss = F.mse_loss(noise_pred, noise)

            # Physics constraint losses on predicted x0
            if any(w > 0 for w in [self.strength_weight, self.density_weight,
                                    self.connectivity_weight]):
                alpha_cumprod_t = self.scheduler_noise.alpha_cumprod[t][:, None]
                pred_x0 = (xt - torch.sqrt(1 - alpha_cumprod_t) * noise_pred) / \
                          torch.sqrt(alpha_cumprod_t)
                pred_x0 = torch.clamp(pred_x0, -1, 1)
                pred_fp = (pred_x0 + 1) / 2  # scale to [0, 1]

                phys_loss, _ = self.physics.compute(
                    pred_fp, prop[batch_idx],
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
        x0 = fp * 2 - 1
        t = torch.randint(0, self.n_timesteps, (len(fp),), device=DEVICE)
        xt, noise = self.scheduler_noise.add_noise(x0, t)
        noise_pred = self.model(xt, t, prop)
        return F.mse_loss(noise_pred, noise).item()

    def fit(self, fingerprints: np.ndarray, properties: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            n_epochs: int = N_EPOCHS, verbose: bool = True) -> dict:
        """Train the diffusion model."""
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
                val_str = f" | Val Loss: {self.val_losses[-1]:.6f}" if self.val_losses else ""
                print(f"  Epoch {epoch+1}/{n_epochs} | Train Loss: {train_loss:.6f}{val_str}")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {'train_losses': self.train_losses, 'val_losses': self.val_losses}

    @torch.no_grad()
    def generate(self, target_properties: np.ndarray,
                  threshold: float = 0.5) -> np.ndarray:
        """Generate fingerprints via reverse diffusion.

        Args:
            target_properties: (n_samples, 2) [mass, strength]
            threshold: binarization threshold

        Returns:
            fingerprints: (n_samples, N_ELEMENTS) binary array
        """
        self.model.eval()
        n = len(target_properties)
        prop_t = torch.FloatTensor(target_properties).to(DEVICE)

        # Start from pure noise
        x = torch.randn(n, N_ELEMENTS, device=DEVICE)

        # Reverse diffusion
        for t in reversed(range(self.n_timesteps)):
            t_batch = torch.full((n,), t, device=DEVICE, dtype=torch.long)
            noise_pred = self.model(x, t_batch, prop_t)
            x = self.scheduler_noise.step(noise_pred, t, x)

        # Convert from [-1, 1] to [0, 1] and threshold
        x = (x + 1) / 2
        x = torch.clamp(x, 0, 1)
        return (x.cpu().numpy() > threshold).astype(np.float32)

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "diffusion.pt")
        torch.save(self.model.state_dict(), path)

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "diffusion.pt")
        self.model.load_state_dict(torch.load(path, map_location=DEVICE))
