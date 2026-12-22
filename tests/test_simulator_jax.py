"""Tests of the JAX propagation against the SciPy one, on the same modes.

Skipped without JAX. The CUDA cases are skipped without a GPU that JAX can use.
"""

from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest

import simulator as sim

pytest.importorskip("jax")


CONFIG = sim.OpticalConfig(pixel_size_nm=8.0)
TOLERANCE = {"rtol": 1e-14, "atol": 1e-15}


def _devices():
    try:
        sim.array_backend("jax", "cuda")
    except RuntimeError as error:
        skip = pytest.mark.skip(reason=str(error))
        return ["cpu", pytest.param("cuda", marks=skip)]
    return ["cpu", "cuda"]


@pytest.fixture(params=_devices())
def device(request):
    return request.param


@pytest.fixture(params=[True, False], ids=["jit", "eager"])
def jit(request):
    return request.param


@pytest.fixture(autouse=True)
def cold_caches():
    sim.clear_mode_cache()


def image(mask, config=CONFIG, *, device="cpu", jit=True):
    xp, target = sim.array_backend("jax", device)
    return sim.simulate_aerial_image(mask, config, xp=xp, device=target, jit=jit)


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_matches_scipy(size, focus, device, jit):
    # Not symmetric, so a transposed or mirrored kernel would show.
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    xp, target = sim.array_backend("jax", device)
    values, modes = (xp.asarray(a, device=target) for a in sim.coherent_modes(size, config))
    actual = sim.propagate(xp.asarray(mask, device=target), values, modes, xp=xp, jit=jit)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(
        actual, sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_modes_built_with_jax_give_the_same_image(size, focus, device, jit):
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    actual = image(mask, config, device=device, jit=jit)
    np.testing.assert_allclose(
        actual, sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


def test_modes_built_with_jax_match_the_scipy_ones(device):
    xp, target = sim.array_backend("jax", device)
    built = sim._cached_modes(64, CONFIG, xp=xp, device=target, jit=True)
    values, modes = sim.coherent_modes(64, CONFIG)
    assert built.modes.device == target
    np.testing.assert_allclose(np.asarray(built.values), values, rtol=1e-9)

    # Eigenvectors are defined up to a phase, and up to a rotation within a
    # degenerate pair, so compare the kernel they add up to.
    def kernel(values, modes):
        flat = np.asarray(modes).reshape(len(modes), -1)
        return (flat.T * np.asarray(values)) @ flat.conj()

    np.testing.assert_allclose(
        kernel(built.values, built.modes), kernel(values, modes), rtol=0, atol=1e-10
    )


def test_zero_and_open_field(device, jit):
    zero = image(np.zeros((64, 64)), device=device, jit=jit)
    np.testing.assert_array_equal(zero, 0.0)
    unit = image(np.ones((64, 64)), device=device, jit=jit)
    np.testing.assert_allclose(unit, 1.0, **TOLERANCE)


def test_scaling_and_translation(device):
    mask = np.random.default_rng(3).random((64, 64))
    base = image(mask, device=device)
    assert np.all(np.isfinite(base)) and np.all(base >= 0)
    np.testing.assert_allclose(
        image(0.5 * mask, device=device), 0.25 * base, **TOLERANCE
    )
    shifted = image(np.roll(mask, (3, 10), (0, 1)), device=device)
    np.testing.assert_allclose(shifted, np.roll(base, (3, 10), (0, 1)), **TOLERANCE)


def test_result_is_on_the_requested_device(device):
    xp, target = sim.array_backend("jax", device)
    assert target.platform == ("gpu" if device == "cuda" else "cpu")
    values, modes = sim.coherent_modes(64, CONFIG, xp=xp, device=target, jit=True)
    assert modes.device == values.device == target
    assert modes.dtype == np.complex128 and values.dtype == np.float64
    mask = xp.asarray(np.random.default_rng(1).random((64, 64)), device=target)
    for jit in (True, False):
        result = sim.propagate(mask, values, modes, xp=xp, jit=jit)
        assert result.device == target
        assert result.dtype == np.float64


@pytest.mark.parametrize("batch_size", [7, 128, 1000])
def test_shared_tcc_batching(batch_size, device):
    """Check both the scan and its final short batch against the NumPy result."""
    xp, target = sim.array_backend("jax", device)
    config = replace(CONFIG, defocus_nm=60., source_batch_size=batch_size)
    frequencies, _ = sim._kernel_grid(64, config)
    source, area = sim._source_samples(config)
    args = (frequencies, source, area, config.wavelength_nm,
            config.numerical_aperture, config.medium_index,
            sim._defocus_coefficient(config))
    expected = sim._assemble_tcc(frequencies, config, sim.PhaseTimer())
    import jax

    def build(*args):
        return sim._tcc(*args, batch_size=batch_size, xp=jax.numpy,
                        scan=jax.lax.scan)

    actual = jax.jit(build)(*(jax.device_put(arg, target) for arg in args))
    assert actual.device == target
    np.testing.assert_allclose(actual, expected, **TOLERANCE)


def test_eigh_does_not_require_scipy_jax_support(device, jit, monkeypatch):
    """The JAX eigensolve must work even when SciPy cannot accept JAX arrays."""
    xp, target = sim.array_backend("jax", device)
    import jax

    def unsupported(*args, **kwargs):
        raise AssertionError("JAX eigensolves must not call scipy.linalg.eigh")

    monkeypatch.setattr(sim.scipy.linalg, "eigh", unsupported)
    tcc = jax.device_put(np.diag(np.arange(1., 6.)).astype(np.complex128), target)

    def solve(a):
        return sim._leading_eigenpairs(a, 2, xp=xp)

    values, vectors = (jax.jit(solve) if jit else solve)(tcc)
    assert values.device == vectors.device == target
    assert values.shape == (3,) and vectors.shape == (5, 3)
    np.testing.assert_array_equal(values, [3., 4., 5.])
    np.testing.assert_allclose(tcc @ vectors, vectors * values, **TOLERANCE)


def test_nonsquare_mask_is_rejected():
    xp, target = sim.array_backend("jax", "cpu")
    values, modes = sim.coherent_modes(64, CONFIG, xp=xp, device=target)
    with pytest.raises(ValueError, match="square mask"):
        sim.propagate(xp.ones((64, 65), dtype=xp.float64), values, modes, xp=xp)


def test_modes_of_another_focus_are_not_reused():
    mask = np.random.default_rng(5).random((64, 64))
    focused = replace(CONFIG, defocus_nm=80.0)
    first = image(mask)
    second = image(mask, focused)
    assert not np.allclose(first, second, **TOLERANCE)
    np.testing.assert_allclose(
        second, sim.simulate_aerial_image(mask, focused), **TOLERANCE
    )
    np.testing.assert_allclose(image(mask), first, rtol=0, atol=0)


def test_single_precision_inputs_are_rejected():
    xp, target = sim.array_backend("jax", "cpu")
    values, modes = sim.coherent_modes(64, CONFIG, xp=xp, device=target)
    with pytest.raises(TypeError):
        sim.propagate(xp.ones((64, 64), dtype=xp.float64), values,
                      modes.astype(xp.complex64), xp=xp)
    with pytest.raises(TypeError):
        sim.propagate(xp.ones((64, 64), dtype=xp.float32), values, modes, xp=xp)


def test_unknown_device_name():
    with pytest.raises(ValueError):
        sim.array_backend("jax", "gpu0")


def test_scipy_path_does_not_import_jax():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import numpy, simulator, lithography; "
        "simulator.simulate_aerial_image(numpy.ones((64, 64)), "
        "simulator.OpticalConfig(pixel_size_nm=8.0)); "
        "assert 'jax' not in sys.modules"
    )
    source = str(sim.__file__).rsplit("/", 1)[0]
    subprocess.run([sys.executable, "-c", code, source], check=True)



def test_shared_cache_separates_backends_and_compilation():
    xp, target = sim.array_backend("jax", "cpu")
    host = sim._cached_modes(64, CONFIG)
    eager = sim._cached_modes(64, CONFIG, xp=xp, device=target, jit=False)
    compiled = sim._cached_modes(64, CONFIG, xp=xp, device=target, jit=True)
    assert isinstance(host.values, np.ndarray)
    assert eager.values.device == compiled.values.device == target
    assert sim._cached_modes(64, CONFIG, xp=xp, device=target, jit=True) is compiled
    assert sim._cached_modes(64, CONFIG) is host
    assert sim._cached_modes.cache_info().currsize == 3
    sim.clear_mode_cache()
    assert sim._cached_modes.cache_info().currsize == 0


@pytest.mark.parametrize("backend, device", [("numpy", "cuda"), ("other", "cpu")])
def test_invalid_backend_selection(backend, device):
    with pytest.raises(ValueError):
        sim.array_backend(backend, device)
