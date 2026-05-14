"""Gaussian Process Regression forward model."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import MODEL_DIR
from utils.metrics import per_target_metrics


class GPRForwardModel:
    """GPR for predicting mass and compressive strength.

    Uses separate GPR models for each target variable.
    """

    def __init__(self):
        kernel = (ConstantKernel(1.0, (1e-3, 1e6))
                  * RBF(length_scale=10.0, length_scale_bounds=(1e-2, 1e4))
                  + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e2)))
        self.gpr_mass = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=15, normalize_y=True,
            max_iter=200
        )
        self.gpr_strength = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=15, normalize_y=True,
            max_iter=200
        )
        self.scaler = StandardScaler()

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            verbose: bool = True) -> dict:
        """Train GPR models.

        Args:
            X_train: (n_samples, n_features) fingerprint array
            y_train: (n_samples, 2) [mass, strength]
            X_val, y_val: validation data (unused for GPR, kept for API consistency)
            verbose: print progress

        Returns:
            history: empty dict (GPR has no training history)
        """
        X_scaled = self.scaler.fit_transform(X_train)

        if verbose:
            print("  Training GPR for mass...")
        self.gpr_mass.fit(X_scaled, y_train[:, 0])

        if verbose:
            print("  Training GPR for compressive strength...")
        self.gpr_strength.fit(X_scaled, y_train[:, 1])

        if verbose:
            print("  GPR training complete.")

        return {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict mass and strength.

        Returns:
            predictions: (n_samples, 2) array
        """
        X_scaled = self.scaler.transform(X)
        mass_pred = self.gpr_mass.predict(X_scaled)
        strength_pred = self.gpr_strength.predict(X_scaled)
        return np.column_stack([mass_pred, strength_pred])

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple:
        """Predict with uncertainty estimates.

        Returns:
            predictions: (n_samples, 2) mean predictions
            uncertainties: (n_samples, 2) standard deviations
        """
        X_scaled = self.scaler.transform(X)

        mass_mean, mass_std = self.gpr_mass.predict(X_scaled, return_std=True)
        strength_mean, strength_std = self.gpr_strength.predict(X_scaled, return_std=True)

        predictions = np.column_stack([mass_mean, strength_mean])
        uncertainties = np.column_stack([mass_std, strength_std])

        return predictions, uncertainties

    def get_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Compute evaluation metrics on test set."""
        pred = self.predict(X_test)
        return per_target_metrics(y_test, pred, ['mass', 'compressive_strength'])

    def save(self, path: str = None):
        import pickle
        if path is None:
            path = str(MODEL_DIR / "gpr_forward.pkl")
        with open(path, 'wb') as f:
            pickle.dump({
                'gpr_mass': self.gpr_mass,
                'gpr_strength': self.gpr_strength,
                'scaler': self.scaler
            }, f)

    def load(self, path: str = None):
        import pickle
        if path is None:
            path = str(MODEL_DIR / "gpr_forward.pkl")
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.gpr_mass = data['gpr_mass']
            self.gpr_strength = data['gpr_strength']
            self.scaler = data['scaler']
