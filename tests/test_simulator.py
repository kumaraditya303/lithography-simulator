"""Numerical tests of the optical model."""

from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest

import lithography as lith
from generate_reference import CASES, case_mask, load_simulator

REFERENCE = Path(__file__).with_name("reference.npz")
CONFIG = lith.OpticalConfig(pixel_size_nm=8.0)
TOLERANCE = {"rtol": 1e-8, "atol": 1e-10}


@pytest.fixture(autouse=True)
def cold_cache():
    lith.clear_mode_cache()


@pytest.fixture
def mask():
    return np.random.default_rng(7).random((64, 64))


def tcc_for(size, config):
    frequencies, _ = lith._kernel_grid(size, config)
    return lith._assemble_tcc(frequencies, config, lith.PhaseTimer())


@pytest.mark.parametrize("name", CASES)
def test_matches_upstream_reference(name):
    size, pixel, focus = CASES[name]
    config = lith.OpticalConfig(pixel_size_nm=pixel, defocus_nm=focus)
    # A cut through a degenerate cluster would make the image basis-dependent.
    assert lith._cached_modes(size, config).truncation_gap > 1e-5
    actual = lith.simulate_aerial_image(case_mask(name), config)
    with np.load(REFERENCE) as reference:
        np.testing.assert_allclose(actual, reference[name], **TOLERANCE)


@pytest.mark.skipif(
    "UPSTREAM_SIMULATOR" not in os.environ,
    reason="UPSTREAM_SIMULATOR does not name the upstream simulator.py",
)
@pytest.mark.parametrize("size, focus", [(256, 0.0), (1024, 0.0), (1024, 60.0)])
def test_matches_upstream_live(size, focus):
    upstream = load_simulator(os.environ["UPSTREAM_SIMULATOR"])
    mask = np.random.default_rng(3).random((size, size))
    expected = upstream.simulate_aerial_image(
        mask, upstream.OpticalConfig(defocus_nm=focus)
    )
    actual = lith.simulate_aerial_image(mask, lith.OpticalConfig(defocus_nm=focus))
    np.testing.assert_allclose(actual, expected, **TOLERANCE)


@pytest.mark.parametrize("size", [64, 65])
def test_image_invariants(size):
    mask = np.random.default_rng(size).random((size, size))
    image = lith.simulate_aerial_image(mask, CONFIG)
    assert image.shape == mask.shape
    assert image.dtype == np.float64
    assert np.all(np.isfinite(image)) and np.all(image >= 0)
    assert not np.any(lith.simulate_aerial_image(np.zeros_like(mask), CONFIG))
    np.testing.assert_allclose(
        lith.simulate_aerial_image(0.3 * mask, CONFIG), 0.09 * image, **TOLERANCE
    )
    np.testing.assert_allclose(
        lith.simulate_aerial_image(np.roll(mask, (5, -9), (0, 1)), CONFIG),
        np.roll(image, (5, -9), (0, 1)),
        **TOLERANCE,
    )


@pytest.mark.parametrize("intensity", [1.0, 2.5])
def test_open_field_intensity(intensity):
    config = replace(CONFIG, open_field_intensity=intensity, defocus_nm=25.0)
    image = lith.simulate_aerial_image(np.ones((64, 64)), config)
    np.testing.assert_allclose(image, intensity, **TOLERANCE)


def test_axes_are_not_swapped():
    # The source is symmetric under transposition, so the model must be too;
    # an L-shaped mask shows that the image itself is not symmetric.
    _, pixel, focus = CASES["elbow"]
    config = lith.OpticalConfig(pixel_size_nm=pixel, defocus_nm=focus)
    mask = case_mask("elbow")
    image = lith.simulate_aerial_image(mask, config)
    assert np.abs(image - image.T).max() > 0.1
    np.testing.assert_allclose(
        lith.simulate_aerial_image(mask.T, config), image.T, **TOLERANCE
    )


@pytest.mark.parametrize("focus", [0.0, 60.0])
def test_tcc_and_modes(focus):
    config = replace(CONFIG, defocus_nm=focus)
    tcc = tcc_for(64, config)
    np.testing.assert_array_equal(tcc, tcc.conj().T)
    eigenvalues = np.linalg.eigvalsh(tcc)[::-1]
    assert eigenvalues[-1] > -1e-12 * eigenvalues[0]

    prepared = lith._cached_modes(64, config)
    values, modes = prepared.values, prepared.modes
    assert len(values) == config.mode_count and prepared.tcc_size == len(tcc)
    assert np.all(values > 0) and np.all(np.diff(values) <= 0)
    np.testing.assert_allclose(
        values / values[0], eigenvalues[: len(values)] / eigenvalues[0], **TOLERANCE
    )
    vectors = modes.reshape(len(modes), -1)
    np.testing.assert_allclose(
        vectors.conj() @ vectors.T, np.eye(len(modes)), rtol=0, atol=1e-12
    )


def test_all_modes_reconstruct_the_tcc():
    prepared = lith._cached_modes(64, replace(CONFIG, mode_count=10_000))
    assert prepared.truncation_gap is None
    vectors = prepared.modes.reshape(len(prepared.modes), -1)
    rebuilt = (prepared.values[:, None] * vectors).T @ vectors.conj()
    tcc = tcc_for(64, CONFIG)
    center = len(tcc) // 2
    np.testing.assert_allclose(
        rebuilt, tcc / tcc[center, center].real, rtol=0, atol=1e-10
    )


def test_batching_does_not_change_the_tcc():
    np.testing.assert_allclose(
        tcc_for(64, replace(CONFIG, source_batch_size=7)), tcc_for(64, CONFIG)
    )


def test_fft_workers(mask):
    np.testing.assert_allclose(
        lith.simulate_aerial_image(mask, CONFIG, fft_workers=4),
        lith.simulate_aerial_image(mask, CONFIG),
        **TOLERANCE,
    )


def test_memory_layout_does_not_matter(mask):
    image = lith.simulate_aerial_image(np.asfortranarray(mask), CONFIG)
    assert image.flags.c_contiguous
    np.testing.assert_array_equal(image, lith.simulate_aerial_image(mask, CONFIG))


def test_cache_separates_configurations(mask):
    configs = [replace(CONFIG, defocus_nm=focus) for focus in (0.0, 60.0)]
    cold = [lith.simulate_aerial_image(mask, config) for config in configs]
    assert np.abs(cold[0] - cold[1]).max() > 1e-3
    info = lith._cached_modes.cache_info()
    assert (info.hits, info.misses) == (0, 2)
    for config, expected in zip(configs, cold):
        np.testing.assert_array_equal(
            lith.simulate_aerial_image(mask, config), expected
        )
    assert lith._cached_modes.cache_info().hits == 2


def test_cached_modes_are_read_only():
    for array in lith.coherent_modes(64, CONFIG):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_degenerate_cut_warns():
    # Eigenvalues 20 and 21 are a degenerate pair in this configuration.
    with pytest.warns(RuntimeWarning, match="degenerate"):
        lith.coherent_modes(64, replace(CONFIG, mode_count=20))


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((8, 9)),
        np.ones(8),
        np.ones((2, 2)),
        np.full((64, 64), np.nan),
        np.full((64, 64), -1.0),
        np.ones((64, 64), dtype=complex),
        np.full((64, 64), "1"),
    ],
)
def test_invalid_masks(bad):
    with pytest.raises(ValueError, match="mask"):
        lith.simulate_aerial_image(bad, CONFIG)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"numerical_aperture": 1.5}, "medium_index"),
        ({"wavelength_nm": 0.0}, "positive"),
        ({"defocus_nm": float("nan")}, "finite"),
        ({"mode_count": 2.5}, "integers"),
        ({"source_grid_size": 2}, "source"),
        ({"source_sigma_inner": 0.95}, "sigma"),
        ({"pixel_size_nm": 80.0}, "too small"),
    ],
)
def test_invalid_optics(changes, message):
    with pytest.raises(ValueError, match=message):
        lith.coherent_modes(64, replace(CONFIG, **changes))


def test_masks():
    grating = lith.make_mask("line-space", 64, 8.0, 128.0, 64.0)
    assert grating.mean() == 0.5
    np.testing.assert_array_equal(grating, np.roll(grating, 16, axis=1))
    np.testing.assert_array_equal(grating, grating[:1].repeat(64, axis=0))
    assert lith.make_mask("isolated-line", 64, 8.0, 0.0, 64.0).sum() == 8 * 64
    assert lith.make_mask("contacts", 64, 8.0, 128.0, 64.0).mean() == 0.25
    assert lith.make_mask("checkerboard", 64, 8.0, 128.0, 64.0).mean() == 0.5
    with pytest.warns(UserWarning, match="periodic boundary"):
        lith.make_mask("contacts", 64, 8.0, 160.0, 80.0)
    for pitch, width in ((128.0, 4.0), (64.0, 64.0), (400.0, 64.0), (1e4, 600.0)):
        with pytest.raises(ValueError):
            lith.make_mask("line-space", 64, 8.0, pitch, width)


def test_self_test():
    assert len(lith.self_test()) == 7
