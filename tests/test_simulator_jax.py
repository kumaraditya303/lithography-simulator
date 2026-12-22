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
import simulator_jax as sj  # noqa: E402

CONFIG = sim.OpticalConfig(pixel_size_nm=8.0)
TOLERANCE = {"rtol": 1e-8, "atol": 1e-10}


def _devices():
    try:
        sj.select_device("cuda")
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
    sj.clear_device_cache()


def image(mask, config=CONFIG, *, device="cpu", jit=True, setup="scipy"):
    return sj.simulate_aerial_image(mask, config, device=device, jit=jit, setup=setup)


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_matches_scipy(size, focus, device, jit):
    # Not symmetric, so a transposed or mirrored kernel would show.
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    actual = image(mask, config, device=device, jit=jit)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(
        actual, sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_modes_built_with_jax_give_the_same_image(size, focus, device):
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    actual = image(mask, config, device=device, setup="jax")
    np.testing.assert_allclose(
        actual, sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


def test_modes_built_with_jax_match_the_scipy_ones(device):
    target, _ = sj.select_device(device)
    built = sj.build_modes(64, CONFIG, target)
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


def test_unknown_setup_name():
    with pytest.raises(ValueError):
        image(np.ones((64, 64)), setup="numpy")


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
    target, _ = sj.select_device(device)
    assert target.platform == ("gpu" if device == "cuda" else "cpu")
    values, modes = sim.coherent_modes(64, CONFIG)
    prepared = sj.put_modes(values, modes, 64, target)
    assert prepared.modes.dtype == np.complex128
    assert prepared.values.dtype == np.float64
    mask = sj.put_mask(np.random.default_rng(1).random((64, 64)), target)
    for jit in (True, False):
        result = sj.propagate(mask, prepared, jit=jit)
        assert result.device == target
        assert result.dtype == np.float64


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
    target, _ = sj.select_device("cpu")
    values, modes = sim.coherent_modes(64, CONFIG)
    with pytest.raises(TypeError):
        sj.put_modes(values, modes.astype(np.complex64), 64, target)
    prepared = sj.put_modes(values, modes, 64, target)
    with pytest.raises(TypeError):
        sj.propagate(sj._jax().numpy.ones((64, 64), dtype=np.float32), prepared)


def test_unknown_device_name():
    with pytest.raises(ValueError):
        sj.select_device("gpu0")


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
