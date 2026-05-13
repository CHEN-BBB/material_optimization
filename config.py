"""Global configuration for lattice optimization framework."""

import os
from pathlib import Path

# === Paths ===
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODEL_DIR = OUTPUT_DIR / "models"
VIS_DIR = OUTPUT_DIR / "visualization"

for d in [DATA_DIR, OUTPUT_DIR, MODEL_DIR, VIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# === RVE (Representative Volume Element) ===
RVE_SIZE = 20.0          # mm (cube edge length)
GRID_N = 3               # 3x3x3 vertex grid
N_VERTICES = GRID_N ** 3 # 27 vertices
TRUSS_DIAMETER = 1.5     # mm

# Compute number of possible elements (26-connected neighborhood)
# For each pair of vertices, element exists if max(|di|,|dj|,|dk|) = 1
N_ELEMENTS = 0
for i1 in range(GRID_N):
    for j1 in range(GRID_N):
        for k1 in range(GRID_N):
            for i2 in range(i1, GRID_N):
                for j2 in range(GRID_N):
                    for k2 in range(GRID_N):
                        if i1 == i2 and j1 == j2 and k1 == k2:
                            continue
                        if i1 == i2 and (j2 < j1 or (j2 == j1 and k2 <= k1)):
                            continue
                        if max(abs(i1-i2), abs(j1-j2), abs(k1-k2)) == 1:
                            N_ELEMENTS += 1

# Vertex positions: (i, j, k) for i,j,k in {0,1,2}, scaled to RVE_SIZE
VERTEX_SPACING = RVE_SIZE / (GRID_N - 1)  # 10mm between adjacent vertices

# === Material: PLA ===
ELASTIC_MODULUS = 1.42e3   # MPa (1.42 GPa)
POISSON_RATIO = 0.3
DENSITY = 1.2e-6           # kg/mm³ (1200 kg/m³ converted)
TENSILE_STRENGTH = 33.0    # MPa
COMPRESSIVE_STRENGTH = 48.0  # MPa

# === Simulation ===
COMPRESSION_SPEED = 1.0    # mm/s
MAX_DISPLACEMENT = RVE_SIZE * 0.5  # max compression = 50% of height
N_SUBSTEPS = 80            # loading substeps

# === Dataset ===
DEFAULT_N_SAMPLES = 1500
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# === ML Training ===
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
CGAN_LR = 1e-4              # lower LR for GAN training stability
N_EPOCHS = 200
LATENT_DIM = 64            # latent space dimension for generative models

# Lazy device detection — only import torch when first accessed
_DEVICE = None

def get_device():
    global _DEVICE
    if _DEVICE is None:
        try:
            import torch
            _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            _DEVICE = "cpu"
    return _DEVICE

class _DeviceProxy:
    """Lazy string proxy — avoids importing torch at module load time."""
    def __str__(self):
        return get_device()
    def __eq__(self, other):
        return str(self) == str(other)

DEVICE = _DeviceProxy()
