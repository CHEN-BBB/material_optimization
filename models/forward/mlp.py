"""MLP (Multi-Layer Perceptron) forward regression model.

Predicts mass and compressive strength from lattice fingerprints.
"""

import torch
import torch.nn as nn
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DEVICE, N_ELEMENTS, BATCH_SIZE, LEARNING_RATE, N_EPOCHS, MODEL_DIR
from utils.metrics import per_target_metrics


class MLPRegressor(nn.Module):
    """MLP for predicting (mass, compressive_strength) from fingerprints."""

    def __init__(self, input_dim: int = N_ELEMENTS, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 2))  # mass, strength
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class MLPTrainer:
    """Training and evaluation for MLP forward model."""

    def __init__(self, input_dim: int = N_ELEMENTS, lr: float = LEARNING_RATE,
                 log_transform_strength: bool = False):
        self.model = MLPRegressor(input_dim).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=10, factor=0.5
        )
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []
        self.log_transform_strength = log_transform_strength

    def train_epoch(self, X_train: torch.Tensor, y_train: torch.Tensor) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        indices = torch.randperm(len(X_train))
        for start in range(0, len(X_train), BATCH_SIZE):
            batch_idx = indices[start:start + BATCH_SIZE]
            X_batch = X_train[batch_idx]
            y_batch = y_train[batch_idx]

            self.optimizer.zero_grad()
            pred = self.model(X_batch)
            loss = self.criterion(pred, y_batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    @torch.no_grad()
    def evaluate(self, X: torch.Tensor, y: torch.Tensor) -> tuple:
        self.model.eval()
        pred = self.model(X)
        loss = self.criterion(pred, y).item()
        return loss, pred.cpu().numpy()

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray,
            n_epochs: int = N_EPOCHS, verbose: bool = True) -> dict:
        """Train the MLP model.

        Args:
            X_train, y_train: training data
            X_val, y_val: validation data
            n_epochs: number of training epochs
            verbose: print progress

        Returns:
            history: dict with training history
        """
        # Normalize targets so mass (~0.001) and strength (~0.5) contribute equally
        y_train_t = y_train.copy()
        if self.log_transform_strength:
            y_train_t[:, 1] = np.log1p(y_train_t[:, 1])
        self.y_mean = np.mean(y_train_t, axis=0)
        self.y_std = np.std(y_train_t, axis=0) + 1e-8
        y_train = y_train_t

        X_train_t = torch.FloatTensor(X_train).to(DEVICE)
        y_train_t = torch.FloatTensor((y_train - self.y_mean) / self.y_std).to(DEVICE)
        X_val_t = torch.FloatTensor(X_val).to(DEVICE)
        y_val_t = y_val.copy()
        if self.log_transform_strength:
            y_val_t[:, 1] = np.log1p(y_val_t[:, 1])
        y_val_t = torch.FloatTensor((y_val_t - self.y_mean) / self.y_std).to(DEVICE)

        best_val_loss = float('inf')
        best_state = None

        for epoch in range(n_epochs):
            train_loss = self.train_epoch(X_train_t, y_train_t)
            val_loss, _ = self.evaluate(X_val_t, y_val_t)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = self.model.state_dict().copy()

            if verbose and (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs} | "
                      f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict mass and strength for fingerprints."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(DEVICE)
            pred_norm = self.model(X_t).cpu().numpy()
        # Denormalize
        if hasattr(self, 'y_mean'):
            pred = pred_norm * self.y_std + self.y_mean
            if self.log_transform_strength:
                pred[:, 1] = np.expm1(pred[:, 1])
            return pred
        return pred_norm

    def get_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Compute evaluation metrics on test set."""
        pred = self.predict(X_test)
        return per_target_metrics(y_test, pred, ['mass', 'compressive_strength'])

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "mlp_forward.pt")
        torch.save({
            'model_state': self.model.state_dict(),
            'y_mean': self.y_mean,
            'y_std': self.y_std,
        }, path)

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "mlp_forward.pt")
        checkpoint = torch.load(path, map_location=DEVICE)
        self.model.load_state_dict(checkpoint['model_state'])
        self.y_mean = checkpoint['y_mean']
        self.y_std = checkpoint['y_std']
