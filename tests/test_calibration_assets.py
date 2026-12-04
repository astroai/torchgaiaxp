"""Standalone provenance checks and analytic invariants for calibration helpers."""

import numpy as np
import pytest
import torch

from torchgaiaxp import XPDesign, _assets, unpack_correlations
from torchgaiaxp._correction import correct_coefficients
from torchgaiaxp.epoch import BSplineBasis, ConcatenatedBasis, ScaledBasis, TopHatBasis
from torchgaiaxp.photometry import correction_factors


@pytest.mark.parametrize(
    "release,asset_source,minimum,maximum",
    [
        ("dr3", "2.2.0", (3e-3, 1e-7), (3.5e-3, 2e-6)),
        ("dr4", "3.0.0", (0, 0), (1e-10, 1e-10)),
    ],
)
def test_release_provenance_and_default_design(release, asset_source, minimum, maximum):
    assert _assets.instrument_meta(release)["gaiaxpy_version"] == asset_source
    assert _assets.systems_meta(release)["_gaiaxpy_version"] == asset_source
    packaged = XPDesign.default(release=release)
    native = XPDesign.absolute(packaged.grid, release=release)
    torch.testing.assert_close(native.merge, packaged.merge, rtol=0, atol=1e-15)
    # DPAC ships its own default matrix. Its DR3 values do not equal a new
    # instrument evaluation, even when the caller supplies the identical grid.
    peak = packaged.design.abs().amax(dim=(1, 2))
    discrepancy = (native.design - packaged.design).abs().amax(dim=(1, 2)) / peak
    for value, lower, upper in zip(discrepancy, minimum, maximum, strict=True):
        assert lower <= value <= upper


def test_scaled_design_updates_the_cached_quadratic_products():
    design = XPDesign.photometric("DR3_SDSS")
    products = design.packed_basis_products()
    scaled = design.scaled(-4.0)
    torch.testing.assert_close(scaled.design, -4.0 * design.design)
    torch.testing.assert_close(scaled.packed_basis_products(), 16.0 * products, rtol=0, atol=0)
    assert scaled.grid is design.grid and scaled.merge is design.merge


def test_packed_design_products_support_repeated_backward_and_inference():
    grid = torch.linspace(400, 700, 5, dtype=torch.float64)
    design = XPDesign.absolute(grid, release="dr4")
    design.design.requires_grad_()
    values = design.design
    expected = 2 * values.sum(dim=-1, keepdim=True).expand_as(values)
    for _ in range(2):
        packed = design.packed_basis_products()
        (gradient,) = torch.autograd.grad(packed.sum(), values)
        torch.testing.assert_close(gradient, expected)

    with torch.inference_mode():
        inference_design = XPDesign.absolute(grid, release="dr4")
        torch.testing.assert_close(inference_design.packed_basis_products(), packed.detach())


def test_unpack_correlations_lower_triangle_order():
    packed = torch.tensor([[0.1, 0.2, -0.3], [0.4, -0.5, 0.6]], dtype=torch.float64)
    expected = packed.new_tensor([
        [[1.0, 0.1, 0.2], [0.1, 1.0, -0.3], [0.2, -0.3, 1.0]],
        [[1.0, 0.4, -0.5], [0.4, 1.0, 0.6], [-0.5, 0.6, 1.0]],
    ])
    actual = unpack_correlations(packed, n=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert unpack_correlations(actual, n=3) is actual


def test_concatenated_basis_orients_rows_and_passes_epoch_context():
    coords = torch.tensor([0.25, 0.75, 1.25, 1.75], dtype=torch.float64)
    spline = BSplineBasis(coords.new_tensor([0, 0, 1, 2, 2]), degree=1)
    step = TopHatBasis(coords.new_tensor([0, 1, 2]))
    combined = ConcatenatedBasis((spline, ScaledBasis(step, lambda epoch: 2.0 if epoch else 1.0)))
    expected = coords.new_tensor([
        [0.75, 0.25, 0, 0], [0.25, 0.75, 0.75, 0.25], [0, 0, 0.25, 0.75],
        [2, 2, 0, 0], [0, 0, 2, 2],
    ])
    assert combined.n_bases == 5
    torch.testing.assert_close(combined.evaluate(coords, object()), expected)


@pytest.mark.parametrize("release", ["dr3", "dr4"])
def test_correction_factors_interior_and_endpoint_selection(release):
    system = f"{release.upper()}_SdssStd"
    start, stop, factors = (
        _assets.system_array(f"correction/{system}/{key}", release)
        for key in ("min", "max", "factors")
    )
    assert start[1] == stop[0]
    midpoint = (start[0] + stop[0]) / 2
    transition = (midpoint + stop[0]) / 2
    magnitudes = torch.tensor([-np.inf, midpoint, transition, stop[0], np.inf, np.nan], dtype=torch.float64)
    expected = np.stack([factors[0], factors[0], factors[:2].mean(axis=0), factors[1], factors[-1], factors[-1]])
    np.testing.assert_allclose(correction_factors(system, magnitudes, release=release), expected, rtol=1e-14)


def test_inverse_coefficient_correction_retries_selected_bin():
    coefficients = np.ones((2, 2, 55), dtype=np.float64)
    expected = coefficients.copy()
    for index, band in enumerate(("bp", "rp")):
        prefix = f"input_correction/{band}"
        high = _assets.instrument_array(f"{prefix}/max", "dr4")
        offsets = _assets.instrument_array(f"{prefix}/offsets", "dr4")
        edge = high[0]
        first, second = offsets[:2, 0]
        assert 0 < first < second
        # The first source moves into the preceding bin and stays there after
        # retry. The second falls in the gap created by a jump in the offsets.
        coefficients[:, index, 0] = [edge + first / 4, edge + (first + second) / 2]
        width = offsets.shape[-1]
        guess = coefficients[:, index, 0] - second
        assert (np.searchsorted(high, guess) == 0).all()
        expected[:, index, :width] = coefficients[:, index, :width] - offsets[0]
        np.testing.assert_array_equal(np.searchsorted(high, expected[:, index, 0]), [0, 1])

    physical = torch.from_numpy(coefficients)
    archive = correct_coefficients(physical, "dr4", inverse=True)
    np.testing.assert_array_equal(archive.numpy(), expected)
    round_trip = correct_coefficients(archive, "dr4")
    torch.testing.assert_close(round_trip[0], physical[0])
    assert not torch.equal(round_trip[1], physical[1])
