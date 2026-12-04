# torchgaiaxp

Calibrate and convert Gaia DR3 and DR4 BP/RP spectra and generate synthetic
photometry in PyTorch. Includes DR4 epoch modeling and simulation. Runs on CPU,
CUDA, and Apple Metal.

## Install

```sh
python -m pip install torchgaiaxp
```

Supports Python 3.11–3.15. Install `torchgaiaxp[epoch]` for HDF5 epoch
calibrations. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Quick start

```python
import torchgaiaxp as tg

spectra, wavelength = tg.calibrate("MEAN_SPECTRUM_XP.parquet", release="dr4")
tg.plot_spectra(spectra.head(1), wavelength)
```

Use a local copy of the [ESA DR4 sample](https://cdn.gea.esac.esa.int/Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum/data/region=A320/sector_002/XpContinuousMeanSpectrum_A320_002_021.parquet)
or another Gaia XP Parquet file.

## Documentation

- [User guide](https://github.com/astroai/torchgaiaxp/blob/main/docs/usage.md) for tensor workflows, photometry, and custom bases.
- [Validation and performance](https://github.com/astroai/torchgaiaxp/blob/main/docs/verification.md) for GaiaXPy parity, benchmarks, and CANFAR.

Related packages include [GaiaXPy](https://github.com/gaia-dpci/GaiaXPy), [PyTorch](https://pytorch.org/), [torchfits](https://github.com/astroai/torchfits), and [Astroquery](https://docs.astropy.org/projects/astroquery/en/stable/).
