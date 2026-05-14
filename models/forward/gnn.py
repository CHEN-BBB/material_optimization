"""Graph Neural Network forward model using PyTorch Geometric.

Treats each lattice as a graph:
- Nodes: 27 vertices with 3D position features
- Edges: active elements (trusses)
- Global readout: predict mass and compressive strength
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys, os

try:
    from torch_geometric.data import Data, Batch
    from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_add_pool
    HAS_PYG = True
except (ImportError, OSError, Exception) as _e:
    HAS_PYG = False
    _PYG_ERR = _e
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DEVICE, N_ELEMENTS, N_VERTICES, BATCH_SIZE, LEARNING_RATE, N_EPOCHS, MODEL_DIR
from data.rve import VERTICES, ELEMENTS
from utils.metrics import per_target_metrics


if HAS_PYG:
    class LatticeGNN(nn.Module):
        """GNN for lattice property prediction.

        Architecture: GCN layers -> global pooling -> MLP head
        """

        def __init__(self, node_features: int = 3, hidden_dim: int = 64,
                     n_gcn_layers: int = 3, dropout: float = 0.3):
            super().__init__()

            self.convs = nn.ModuleList()
            self.bns = nn.ModuleList()

            # First GCN layer
            self.convs.append(GCNConv(node_features, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

            # Additional GCN layers
            for _ in range(n_gcn_layers - 1):
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
                self.bns.append(nn.BatchNorm1d(hidden_dim))

            # MLP head after global pooling
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2)  # mass, strength
            )

        def forward(self, data):
            x, edge_index, batch = data.x, data.edge_index, data.batch

            # GCN layers with residual connections
            for conv, bn in zip(self.convs, self.bns):
                x_new = F.relu(bn(conv(x, edge_index)))
                if x.shape == x_new.shape:
                    x = x_new + x  # residual
                else:
                    x = x_new

            # Global pooling: mean + add
            x_mean = global_mean_pool(x, batch)
            x_add = global_add_pool(x, batch)
            x_pool = torch.cat([x_mean, x_add], dim=1)

            # Predict
            return self.mlp(x_pool)

    def fingerprint_to_graph(fingerprint: np.ndarray) -> Data:
        """Convert a lattice fingerprint to a PyTorch Geometric Data object."""
        x = torch.FloatTensor(VERTICES)
        # Only use the element-level part (ignore appended graph features)
        fp_elements = fingerprint[:N_ELEMENTS]
        active_indices = np.where(fp_elements > 0.5)[0]
        if len(active_indices) == 0:
            edge_index = torch.LongTensor([[0], [0]])
        else:
            edges_src = []
            edges_dst = []
            for idx in active_indices:
                v1, v2 = ELEMENTS[idx]
                edges_src.extend([v1, v2])
                edges_dst.extend([v2, v1])
            edge_index = torch.LongTensor([edges_src, edges_dst])
        return Data(x=x, edge_index=edge_index)

    def fingerprints_to_batch(fingerprints: np.ndarray) -> Batch:
        """Convert a batch of fingerprints to a PyG Batch object."""
        graphs = [fingerprint_to_graph(fp) for fp in fingerprints]
        return Batch.from_data_list(graphs)


class GNNTrainer:
    """Training and evaluation for GNN forward model."""

    def __init__(self, lr: float = LEARNING_RATE):
        if not HAS_PYG:
            raise ImportError(
                f"torch_geometric is required for GNN model ({type(_PYG_ERR).__name__}: {_PYG_ERR}). "
                "Install with: pip install torch-geometric"
            )
        self.model = LatticeGNN().to(DEVICE)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=10, factor=0.5
        )
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []

    def train_epoch(self, fingerprints: np.ndarray, targets: np.ndarray) -> float:
        self.model.train()
        n = len(fingerprints)
        indices = np.random.permutation(n)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, BATCH_SIZE):
            batch_idx = indices[start:start + BATCH_SIZE]
            batch_fp = fingerprints[batch_idx]
            batch_y = targets[batch_idx]

            batch_data = fingerprints_to_batch(batch_fp).to(DEVICE)
            y_tensor = torch.FloatTensor(batch_y).to(DEVICE)

            self.optimizer.zero_grad()
            pred = self.model(batch_data)
            loss = self.criterion(pred, y_tensor)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    @torch.no_grad()
    def evaluate(self, fingerprints: np.ndarray, targets: np.ndarray) -> tuple:
        self.model.eval()
        batch_data = fingerprints_to_batch(fingerprints).to(DEVICE)
        y_tensor = torch.FloatTensor(targets).to(DEVICE)

        pred = self.model(batch_data)
        loss = self.criterion(pred, y_tensor).item()
        return loss, pred.cpu().numpy()

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray,
            n_epochs: int = N_EPOCHS, verbose: bool = True) -> dict:
        self.y_mean = np.mean(y_train, axis=0)
        self.y_std = np.std(y_train, axis=0) + 1e-8
        y_train_norm = (y_train - self.y_mean) / self.y_std
        y_val_norm = (y_val - self.y_mean) / self.y_std

        best_val_loss = float('inf')
        best_state = None

        for epoch in range(n_epochs):
            train_loss = self.train_epoch(X_train, y_train_norm)
            val_loss, _ = self.evaluate(X_val, y_val_norm)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = self.model.state_dict().copy()

            if verbose and (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs} | "
                      f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, pred = self.evaluate(X, np.zeros((len(X), 2)))
        if hasattr(self, 'y_mean'):
            return pred * self.y_std + self.y_mean
        return pred

    def get_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        pred = self.predict(X_test)
        return per_target_metrics(y_test, pred, ['mass', 'compressive_strength'])

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "gnn_forward.pt")
        torch.save({
            'model_state': self.model.state_dict(),
            'y_mean': self.y_mean,
            'y_std': self.y_std,
        }, path)

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "gnn_forward.pt")
        checkpoint = torch.load(path, map_location=DEVICE)
        self.model.load_state_dict(checkpoint['model_state'])
        self.y_mean = checkpoint['y_mean']
        self.y_std = checkpoint['y_std']


if __name__ == "__main__":
    if not HAS_PYG:
        print("torch_geometric not available. GNN test skipped.")
    else:
        from data.fingerprint import random_fingerprint
        fp = random_fingerprint((10, 30))
        graph = fingerprint_to_graph(fp)
        print(f"Graph: {graph}")
        print(f"Nodes: {graph.x.shape}, Edges: {graph.edge_index.shape}")
