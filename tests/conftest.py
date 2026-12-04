from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import torch

from torchgaiaxp import Function, XPSpectra
from torchgaiaxp._tensor import _mps_runtime_error
from torchgaiaxp.io import N_BASES, N_CORR, XPBatch

os.environ.setdefault("MPLBACKEND", "Agg")


def planck(temperature: float):
    def f(wl):
        x = 1.4387769e7 / (wl * temperature)  # hc/(lambda k T), lambda in nm
        return 1e-18 * (500.0 / wl) ** 5 / torch.expm1(x)

    return Function(f)


def make_batch(n: int = 6, seed: int = 0, realistic: bool = True) -> XPBatch:
    rng = np.random.default_rng(seed)
    if realistic:
        temps = np.linspace(3500, 12000, n)
        scales = 10 ** rng.uniform(-1, 1, n)
        coeffs = []
        for t, s in zip(temps, scales):
            xp = XPSpectra.fit(planck(float(t)) * float(s))
            coeffs.append(xp.coefficients[0].numpy())
        coefficients = np.stack(coeffs)
    else:
        coefficients = rng.normal(size=(n, 2, N_BASES)) * np.exp(-np.arange(N_BASES) / 8) * 50
    scale = np.abs(coefficients).max(-1, keepdims=True)
    errors = (np.abs(rng.normal(size=(n, 2, N_BASES))) * 0.01 + 0.002) * scale
    correlations = np.empty((n, 2, N_CORR))
    rows, cols = np.tril_indices(N_BASES, -1)
    for i in range(n):
        for k in range(2):
            a = rng.normal(size=(N_BASES, N_BASES))
            c = a @ a.T + N_BASES * np.eye(N_BASES)
            d = np.sqrt(np.diag(c))
            correlations[i, k] = (c / np.outer(d, d))[rows, cols]
    return XPBatch(
        source_id=np.arange(n, dtype=np.int64) + 1000,
        coefficients=coefficients,
        errors=errors,
        correlations=correlations,
        standard_deviation=rng.uniform(0.8, 2.0, size=(n, 2)),
        n_relevant=rng.integers(20, 55, size=(n, 2)).astype(np.int16),
    )


def drop_bands(batch: XPBatch) -> XPBatch:
    for name in ("coefficients", "errors", "correlations"):
        getattr(batch, name)[1, 1] = np.nan
        getattr(batch, name)[2, 0] = np.nan
    return batch


def frame(batch: XPBatch) -> pd.DataFrame:
    rows = []
    for i in range(len(batch)):
        row = {"source_id": int(batch.source_id[i])}
        for k, b in enumerate(("bp", "rp")):
            present = np.isfinite(batch.coefficients[i, k]).all()
            row[f"{b}_coefficients"] = batch.coefficients[i, k] if present else np.nan
            row[f"{b}_coefficient_errors"] = batch.errors[i, k] if present else np.nan
            row[f"{b}_coefficient_correlations"] = (
                batch.correlations[i, k].astype(np.float64) if present else np.nan
            )
            row[f"{b}_n_parameters"] = N_BASES if present else np.nan
            row[f"{b}_standard_deviation"] = batch.standard_deviation[i, k] if present else np.nan
            row[f"{b}_n_relevant_bases"] = int(batch.n_relevant[i, k]) if present else np.nan
            row[f"{b}_basis_function_id"] = (56 if b == "bp" else 57) if present else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def batch() -> XPBatch:
    return make_batch()


@pytest.fixture(scope="module")
def dr4_frame():
    rows = []
    model = XPSpectra.fit(planck(6500) * 1000.0, release="dr4")
    coefficients = model.coefficients[0].numpy()
    for i, scale in enumerate([1.0, 1e-3, 30.0, 1.0, 1.0]):
        row = {"source_id": 2000 + i, "solution_id": 4545785689505005569}
        for k, (band, width) in enumerate((("bp", 51), ("rp", 55))):
            c = coefficients[k, :width] * scale
            r, j = np.tril_indices(width, -1)
            present = i != 3 + k
            columns = {
                "coefficients": c,
                "coefficient_errors": np.maximum(0.005 * np.abs(c), 0.01),
                "coefficient_correlations": 0.18 ** (r - j),
                "n_parameters": width,
                "standard_deviation": (0.83, 1.41)[k],
                "n_relevant_bases": 18,
            }
            row.update({f"{band}_{name}": value if present else np.nan for name, value in columns.items()})
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def small_ensemble(monkeypatch):
    """Run both implementations on the same seven members of each official ensemble."""
    from torchgaiaxp import _assets, simulator

    original = _assets.tensor

    def model_tensor(store, key, *args, **kwargs):
        value = original(store, key, *args, **kwargs)
        if store == "simulator" and key.rsplit("/", 1)[1] in {
            "lsf_parameters",
            "dispersion_parameters",
            "response",
        }:
            return value[:7]
        return value

    monkeypatch.setattr(_assets, "tensor", model_tensor)
    monkeypatch.setattr(simulator, "_MODEL_CHUNK", 3)


MPS_AVAILABLE = torch.backends.mps.is_available() and _mps_runtime_error() is None
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if MPS_AVAILABLE else [])
