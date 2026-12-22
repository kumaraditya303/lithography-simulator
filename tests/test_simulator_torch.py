"""Tests of the PyTorch propagation against the SciPy one, on the same modes.

Skipped without PyTorch. The CUDA cases are skipped without a GPU that PyTorch can use.
"""

from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest

import simulator as sim

torch = pytest.importorskip("torch")
import simulator_torch as st  # noqa: E402

CONFIG = sim.OpticalConfig(pixel_size_nm=8.0)
TOLERANCE = {"rtol": 1e-8, "atol": 1e-10}


def _devices():
    try:
        st.select_device("cuda")
    except RuntimeError as error:
        skip = pytest.mark.skip(reason=str(error))
        return ["cpu", pytest.param("cuda", marks=skip)]
    return ["cpu", "cuda"]


@pytest.fixture(params=_devices())
def device(request):
    return request.param


@pytest.fixture(autouse=True)
def cold_caches():
    sim.clear_mode_cache()
    st.clear_device_cache()


def image(mask, config=CONFIG, *, device="cpu", setup="scipy"):
    return st.simulate_aerial_image(mask, config, device=device, setup=setup)


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_matches_scipy(size, focus, device):
    # Not symmetric, so a transposed or mirrored kernel would show.
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    actual = image(mask, config, device=device)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(
        actual, sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_modes_built_with_torch_give_the_same_image(size, focus, device):
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    actual = image(mask, config, device=device, setup="torch")
    np.testing.assert_allclose(
        actual, sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


def test_modes_built_with_torch_match_the_scipy_ones(device):
    target, _ = st.select_device(device)
    built = st.build_modes(64, CONFIG, target)
    values, modes = sim.coherent_modes(64, CONFIG)
    assert built.modes.device.type == target.type
    np.testing.assert_allclose(built.values.cpu().numpy(), values, rtol=1e-9)

    # Eigenvectors are defined up to a phase, and up to a rotation within a
    # degenerate pair, so compare the kernel they add up to.
    def kernel(values, modes):
        flat = modes.reshape(len(modes), -1)
        return (flat.T * values) @ flat.conj()

    np.testing.assert_allclose(
        kernel(built.values.cpu().numpy(), built.modes.cpu().numpy()),
        kernel(values, modes),
        rtol=0,
        atol=1e-10,
    )


def test_unknown_setup_name():
    with pytest.raises(ValueError):
        image(np.ones((64, 64)), setup="numpy")


def test_zero_and_open_field(device):
    zero = image(np.zeros((64, 64)), device=device)
    np.testing.assert_array_equal(zero, 0.0)
    unit = image(np.ones((64, 64)), device=device)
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
    target, _ = st.select_device(device)
    assert target.type == device
    values, modes = sim.coherent_modes(64, CONFIG)
    prepared = st.put_modes(values, modes, 64, target)
    assert prepared.modes.dtype == torch.complex128
    assert prepared.values.dtype == torch.float64
    mask = st.put_mask(np.random.default_rng(1).random((64, 64)), target)
    result = st.propagate(mask, prepared)
    assert result.device.type == target.type
    assert result.dtype == torch.float64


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
    target, _ = st.select_device("cpu")
    values, modes = sim.coherent_modes(64, CONFIG)
    with pytest.raises(TypeError):
        st.put_modes(values, modes.astype(np.complex64), 64, target)
    prepared = st.put_modes(values, modes, 64, target)
    with pytest.raises(TypeError):
        st.propagate(torch.ones((64, 64), dtype=torch.float32), prepared)


def test_unknown_device_name():
    with pytest.raises(ValueError):
        st.select_device("gpu0")


def test_scipy_path_does_not_import_torch():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import numpy, simulator, lithography; "
        "simulator.simulate_aerial_image(numpy.ones((64, 64)), "
        "simulator.OpticalConfig(pixel_size_nm=8.0)); "
        "assert 'torch' not in sys.modules"
    )
    source = str(sim.__file__).rsplit("/", 1)[0]
    subprocess.run([sys.executable, "-c", code, source], check=True)
