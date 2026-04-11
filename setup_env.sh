#!/usr/bin/env bash
set -euo pipefail

echo ""
echo "================================================================"
echo "  BACIQ_GPU_WSL Environment Setup"
echo "  Creates conda environment : BACIQ_GPU_WSL"
echo "  GPU backend               : JAX + NumPyro (CUDA 12)"
echo "================================================================"
echo ""

# ----------------------------------------------------------------
# Step 0 — Locate conda
# ----------------------------------------------------------------
if ! command -v conda &>/dev/null; then
    echo "ERROR: conda not found."
    echo "Install Miniconda first: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi
echo "[OK] conda found: $(conda --version)"
echo ""

ENV_NAME="BACIQ_GPU_WSL"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------------------------------------------
# Step 1 — Create conda environment (Python 3.11)
# ----------------------------------------------------------------
echo "[1/4] Creating environment '$ENV_NAME' (Python 3.11)..."
conda create -n "$ENV_NAME" python=3.11 -y
echo "[OK] Environment created."
echo ""

# ----------------------------------------------------------------
# Step 2 — conda-forge packages
# ----------------------------------------------------------------
echo "[2/4] Installing conda-forge packages (pandas, click, pytest, pytest-mock)..."
conda install -n "$ENV_NAME" -c conda-forge pandas click pytest pytest-mock -y
echo "[OK] conda-forge packages installed."
echo ""

# ----------------------------------------------------------------
# Step 3 — JAX (CUDA 12) + NumPyro
# NOTE: jax[cuda12] pulls the matching CUDA/cuDNN wheels automatically.
#       WSL2 shares the Windows GPU driver — no separate CUDA toolkit needed.
# ----------------------------------------------------------------
echo "[3/4] Installing JAX (CUDA 12) + NumPyro..."
echo "      This may take a few minutes (large download ~1-2 GB)."
conda run -n "$ENV_NAME" pip install -U "jax[cuda12]" numpyro
echo "[OK] JAX CUDA + NumPyro installed."
echo ""

# ----------------------------------------------------------------
# Step 4 — Install BACIQ_GPU_WSL package (editable)
# ----------------------------------------------------------------
echo "[4/4] Installing BACIQ_GPU_WSL package (editable)..."
conda run -n "$ENV_NAME" pip install -e "$SCRIPT_DIR"
echo "[OK] BACIQ_GPU_WSL installed."
echo ""

# ----------------------------------------------------------------
# Verification
# ----------------------------------------------------------------
echo "================================================================"
echo "  Verifying installation..."
echo "================================================================"

conda run -n "$ENV_NAME" python - <<'PYEOF'
import sys
import jax
import numpyro
import pandas as pd
from baciq import inference_methods

print("------ Package versions ------")
print(f"Python   : {sys.version.split()[0]}")
print(f"JAX      : {jax.__version__}")
print(f"NumPyro  : {numpyro.__version__}")
print(f"Devices  : {jax.devices()}")
print()

print("------ Quick MCMC smoke test ------")
model = inference_methods.PYMC_Model(samples=50, chains=2, tuning=50, channel='ch0')
proteins, hist = model.mcmc_sample(
    pd.DataFrame({
        'Protein ID': ['a', 'b'],
        'ch0': [100, 900],
        'sum': [1000, 1000]
    }),
    bin_width=0.1
)
print(f"Proteins : {list(proteins)}")
print(f"Samples  : {hist.sum(axis=1)}")
print()
print("SETUP COMPLETE — activate with:  conda activate BACIQ_GPU_WSL")
PYEOF
