# BACIQ_GPU_WSL

A GPU-accelerated fork of [BACIQ](https://github.com/wuhrlab/BACIQ), rewritten with **JAX + NumPyro** to run MCMC sampling on CUDA GPUs via WSL2.

Original paper: ["Bayesian Confidence Intervals for Multiplexed Proteomics Integrate Ion-Statistics with Peptide Quantification Concordance"](https://doi.org/10.1074/mcp.TIR119.001317)

## What's different from BACIQ_GPU

| | BACIQ_GPU | BACIQ_GPU_WSL |
|---|---|---|
| Backend | PyMC3 + Theano | JAX + NumPyro |
| Platform | Windows (CPU) | WSL2 + CUDA GPU |
| Chain method | sequential | `vectorized` (all chains vmapped on GPU) |
| Environment | conda (Windows) | conda (WSL2 Ubuntu) |

## Requirements

- Windows 11 with WSL2 (Ubuntu)
- NVIDIA GPU with CUDA 12 drivers installed on Windows
- Miniconda installed inside WSL2

## Installation

Run the setup script inside WSL2:

```bash
bash /mnt/c/path/to/BACIQ_GPU_WSL/setup_env.sh
```

This creates a conda environment named `BACIQ_GPU_WSL` with JAX (CUDA 12) and NumPyro.

Then install the package:

```bash
# Copy to Linux filesystem first (required due to NTFS limitations)
cp -r /mnt/c/path/to/BACIQ_GPU_WSL ~/BACIQ_GPU_WSL
conda activate BACIQ_GPU_WSL
pip install -e ~/BACIQ_GPU_WSL
```

Verify:

```bash
baciq --help
```

## Running from Jupyter

Launch Jupyter from within the WSL2 conda environment so that `baciq` is on PATH:

```bash
conda activate BACIQ_GPU_WSL
pip install notebook
jupyter notebook --no-browser --port=8888 "/mnt/c/path/to/your/notebooks"
```

Open the URL shown in the terminal in your Windows browser.

## Usage

Same CLI interface as the original BACIQ:

```bash
baciq -i input.csv -o output.csv -c1 ch_num -c2 ch_den \
      --samples 1000 --chains 5 --tuning 1000
```

For best GPU utilization, avoid `--batch-size` or set it large enough to cover all proteins in one batch. Small batches cause repeated JAX JIT recompilation and negate GPU speedup.

## Performance notes

- JAX JIT-compiles the model on the first call. Subsequent calls with the same batch shape are fast.
- `chain_method='vectorized'` vmaps all chains simultaneously onto the GPU — no inter-process overhead.
- Expected speedup over CPU: **5–20x** at publication-level settings (`samples=1000, chains=5, tuning=1000`).
- At very small sample counts the JIT compilation overhead dominates; GPU advantage only becomes clear at `samples≥100`.

## Tests

```bash
conda activate BACIQ_GPU_WSL
cd /mnt/c/path/to/BACIQ_GPU_WSL
pytest tests/ -v
```
