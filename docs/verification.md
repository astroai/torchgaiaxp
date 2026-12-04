# Validation and performance

## DR3 numerical agreement with GaiaXPy 3.0

Tested against GaiaXPy 3.0.0 (`tests/test_against_gaiaxpy.py`, float64):

| Function | Agreement |
|---|---|
| `calibrate` (default and custom grids, truncation, missing bands) | flux 1e-9, errors 1e-6 |
| `calibrate` / `convert` sample correlations (`pack_correlations`) | 1e-5 |
| native absolute bases at any wavelength vs GaiaXPy's custom-grid design | 1e-12 of peak |
| `convert` (custom pseudo-wavelengths, truncation, missing bands) | 1e-9 / 1e-6 |
| `generate`, all 28 systems + legacy aliases: flux, flux error, mag | 1e-7 |
| standardised offsets, JKC_Std/SDSS_Std colour equations | 1e-7 |
| error correction (all G branches) | 1e-7 |
| `inverse_square_root_covariance`, `inverse_covariance`, `chi2` | 1e-8 |
| `pwl_to_wl`, `wl_to_pwl`, `pwl_range`, `wl_range` (tabulated domains) | 1e-12 |

On the DR3 parity fixtures, float32 agrees with float64 to about 1e-4 of the peak.

## Performance benchmark

With the development dependencies installed, run `python scripts/benchmark.py
1024 cpu --threads 2 --release dr4`. The script times the public DataFrame
entry points on matched synthetic spectra and reports warm median and min–max
wall times. It uses float64 by default and samples 64 positions for the
correlation cases to bound the dense covariance size. Use `--release dr3`
to benchmark DR3.

## Headless CUDA verification on CANFAR

Use a headless session with an allocated NVIDIA GPU. Stage a checkout snapshot
in your private CANFAR Vault location. From the checkout root, set
`TORCHGAIAXP_SOURCE` to the `vault:` URI of the snapshot and run the following.

```bash
git ls-files -z --cached --others --exclude-standard |
  tar --no-xattrs --null -czf /tmp/torchgaiaxp-source.tar.gz -T -
vcp /tmp/torchgaiaxp-source.tar.gz "$TORCHGAIAXP_SOURCE"
```

Pass `TORCHGAIAXP_SOURCE` to the headless session environment. Run this job body
on the worker to keep the environment and the unpacked code under `/scratch`.

```bash
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p /scratch/src/torchgaiaxp
cd /scratch/src/torchgaiaxp
vcp "$TORCHGAIAXP_SOURCE" /scratch/torchgaiaxp-source.tar.gz
tar -xzf /scratch/torchgaiaxp-source.tar.gz
export UV_CACHE_DIR=/scratch/torchgaiaxp-uv-cache
uv venv --python python3 .venv
uv pip install --python .venv/bin/python --torch-backend=auto -e '.[dev]' 'gaiaxpy==3.0.0'
export PATH="$PWD/.venv/bin:$PATH"
bash scripts/check_cuda.sh
```

The runner requires CUDA before testing and runs the DR4 float32 benchmark.
Set `TORCHGAIAXP_DR4_PARQUET` to the absolute path of a [published DR4 Parquet sample](usage.md#gaia-dr4) to
include a CPU/CUDA check of real rounded catalogue correlations.

The December 2026 CANFAR audit run used an H100 NVL MIG 3g.47gb instance, Python
3.13, and PyTorch 2.15 with CUDA 13.2. It passed 278 tests, including the released
DR4 Parquet sample. For 1,024 synthetic DR4 sources, median times for the public
table APIs were 29–70 ms in CUDA float32 and 467–546 ms for GaiaXPy 3.0.0 in CPU
float64. Both paths include DataFrame input and output.
