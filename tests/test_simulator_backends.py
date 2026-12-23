"""Device backends use the same simulator kernels and match NumPy results."""

from dataclasses import replace
from functools import partial
import subprocess
import sys

import numpy as np
import pytest

import simulator as sim

CONFIG = sim.OpticalConfig(pixel_size_nm=8.0)
TOLERANCE = {"rtol": 1e-14, "atol": 1e-15}


@pytest.fixture(params=[
    pytest.param(("jax", "cpu", False), id="jax-cpu-eager"),
    pytest.param(("jax", "cpu", True), id="jax-cpu-jit"),
    pytest.param(("torch", "cpu", False), id="torch-cpu-eager"),
    pytest.param(("torch", "cpu", True), id="torch-cpu-jit"),
    pytest.param(("jax", "cuda", False), id="jax-cuda-eager"),
    pytest.param(("jax", "cuda", True), id="jax-cuda-jit"),
    pytest.param(("torch", "cuda", False), id="torch-cuda-eager"),
    pytest.param(("torch", "cuda", True), id="torch-cuda-jit"),
])
def execution(request):
    backend, device, jit = request.param
    pytest.importorskip(backend)
    try:
        xp, target = sim.array_backend(backend, device)
    except RuntimeError as error:
        if device != "cuda":
            raise
        pytest.skip(str(error))
    return dict(xp=xp, device=target, jit=jit)


def compiled(function, execution):
    if not execution["jit"]:
        return function
    if sim.is_torch_namespace(execution["xp"]):
        import torch
        return torch.compile(function)
    import jax
    return jax.jit(function)


@pytest.fixture(autouse=True)
def cold_caches():
    sim.clear_mode_cache()


def image(mask, config=CONFIG, **execution):
    return sim.simulate_aerial_image(mask, config, **execution)


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_matches_scipy(size, focus, execution):
    # Not symmetric, so a transposed or mirrored kernel would show.
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    xp, target = execution["xp"], execution["device"]
    values, modes = (sim.asarray(a, xp=xp, device=target) for a in sim.coherent_modes(size, config))
    actual = sim.propagate(sim.asarray(mask, xp=xp, device=target), values, modes,
                           xp=xp, jit=execution["jit"])
    assert actual.dtype == xp.float64 and actual.device == target
    np.testing.assert_allclose(
        sim.to_numpy(actual), sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


@pytest.mark.parametrize("size", [64, 65])
@pytest.mark.parametrize("focus", [0.0, 60.0, -45.0])
def test_device_modes_give_the_same_image(size, focus, execution):
    mask = np.random.default_rng(7).random((size, size))
    config = replace(CONFIG, defocus_nm=focus)
    actual = image(mask, config, **execution)
    np.testing.assert_allclose(
        sim.to_numpy(actual), sim.simulate_aerial_image(mask, config), **TOLERANCE
    )


def test_device_modes_match_numpy(execution):
    target = execution["device"]
    built = sim._cached_modes(64, CONFIG, **execution)
    values, modes = sim.coherent_modes(64, CONFIG)
    assert built.modes.device == target
    np.testing.assert_allclose(sim.to_numpy(built.values), values, rtol=1e-9)

    # Eigenvectors are defined up to a phase, and up to a rotation within a
    # degenerate pair, so compare the kernel they add up to.
    def kernel(values, modes):
        flat = sim.to_numpy(modes).reshape(len(modes), -1)
        return (flat.T * sim.to_numpy(values)) @ flat.conj()

    np.testing.assert_allclose(
        kernel(built.values, built.modes), kernel(values, modes), rtol=0, atol=1e-10
    )


def test_zero_and_open_field(execution):
    zero = image(np.zeros((64, 64)), **execution)
    np.testing.assert_array_equal(zero, 0.0)
    unit = image(np.ones((64, 64)), **execution)
    np.testing.assert_allclose(unit, 1.0, **TOLERANCE)


def test_scaling_and_translation(execution):
    mask = np.random.default_rng(3).random((64, 64))
    base = image(mask, **execution)
    assert np.all(np.isfinite(base)) and np.all(base >= 0)
    np.testing.assert_allclose(
        image(0.5 * mask, **execution), 0.25 * base, **TOLERANCE
    )
    shifted = image(np.roll(mask, (3, 10), (0, 1)), **execution)
    np.testing.assert_allclose(shifted, np.roll(base, (3, 10), (0, 1)), **TOLERANCE)


@pytest.mark.parametrize("batch_size", [7, 128, 1000])
def test_shared_tcc_batching(batch_size, execution):
    """Check both the scan and its final short batch against the NumPy result."""
    xp, target = execution["xp"], execution["device"]
    config = replace(CONFIG, defocus_nm=60., source_batch_size=batch_size)
    frequencies, _ = sim._kernel_grid(64, config)
    source, area = sim._source_samples(config)
    args = (sim.asarray(frequencies, xp=xp, device=target),
            sim.asarray(source, xp=xp, device=target), area, config.wavelength_nm,
            config.numerical_aperture, config.medium_index,
            sim._defocus_coefficient(config))
    expected = sim._assemble_tcc(frequencies, config, sim.PhaseTimer())
    build = sim._kernel(sim._tcc, xp, execution["jit"], batch_size=batch_size)
    actual = build(*args)
    assert actual.device == target
    np.testing.assert_allclose(sim.to_numpy(actual), expected, **TOLERANCE)


def test_eigh_does_not_require_scipy_device_support(execution, monkeypatch):
    """Device eigensolves must work without SciPy backend support."""
    xp, target = execution["xp"], execution["device"]

    def unsupported(*args, **kwargs):
        raise AssertionError("Device eigensolves must not call scipy.linalg.eigh")

    monkeypatch.setattr(sim.scipy.linalg, "eigh", unsupported)
    tcc = sim.asarray(np.diag(np.arange(1., 6.)).astype(np.complex128), xp=xp, device=target)

    def solve(a):
        return sim._leading_eigenpairs(a, 2, xp=xp)

    values, vectors = compiled(solve, execution)(tcc)
    assert values.device == vectors.device == target
    assert values.shape == (3,) and vectors.shape == (5, 3)
    np.testing.assert_array_equal(sim.to_numpy(values), [3., 4., 5.])
    np.testing.assert_allclose(sim.to_numpy(tcc @ vectors), sim.to_numpy(vectors * values),
                               **TOLERANCE)


def test_nonsquare_mask_is_rejected(execution):
    xp, target = execution["xp"], execution["device"]
    values, modes = sim.coherent_modes(64, CONFIG, xp=xp, device=target)
    with pytest.raises(ValueError, match="square mask"):
        sim.propagate(xp.ones((64, 65), dtype=xp.float64, device=target), values, modes, xp=xp)


def test_modes_of_another_focus_are_not_reused(execution):
    mask = np.random.default_rng(5).random((64, 64))
    focused = replace(CONFIG, defocus_nm=80.0)
    first = image(mask, **execution)
    second = image(mask, focused, **execution)
    assert not np.allclose(first, second, **TOLERANCE)
    np.testing.assert_allclose(
        second, sim.simulate_aerial_image(mask, focused), **TOLERANCE
    )
    np.testing.assert_allclose(image(mask, **execution), first, rtol=0, atol=0)


def test_single_precision_inputs_are_rejected(execution):
    xp, target = execution["xp"], execution["device"]
    values, modes = sim.coherent_modes(64, CONFIG, xp=xp, device=target)
    with pytest.raises(TypeError):
        sim.propagate(xp.ones((64, 64), dtype=xp.float64, device=target), values,
                      xp.astype(modes, xp.complex64), xp=xp)
    with pytest.raises(TypeError):
        sim.propagate(xp.ones((64, 64), dtype=xp.float32, device=target), values, modes, xp=xp)


def test_unknown_device_name():
    with pytest.raises(ValueError):
        sim.array_backend("jax", "gpu0")


def test_numpy_path_does_not_import_optional_backends():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import numpy, simulator, lithography; "
        "simulator.simulate_aerial_image(numpy.ones((64, 64)), "
        "simulator.OpticalConfig(pixel_size_nm=8.0)); "
        "assert not {'jax', 'torch'} & sys.modules.keys()"
    )
    source = str(sim.__file__).rsplit("/", 1)[0]
    subprocess.run([sys.executable, "-c", code, source], check=True)


def test_shared_cache_separates_backends(execution):
    target = execution["device"]
    host = sim._cached_modes(64, CONFIG)
    native = sim._cached_modes(64, CONFIG, **execution)
    assert isinstance(host.values, np.ndarray)
    assert native.values.device == native.modes.device == target
    assert sim._cached_modes(64, CONFIG, **execution) is native
    assert sim._cached_modes(64, CONFIG) is host
    assert sim._cached_modes.cache_info().currsize == 2
    if execution["jit"]:
        eager = sim._cached_modes(64, CONFIG, **(execution | {"jit": False}))
        assert eager is not native
        assert sim._cached_modes.cache_info().currsize == 3
    sim.clear_mode_cache()
    assert sim._cached_modes.cache_info().currsize == 0


def test_readonly_transfers_and_conjugate_host_views(execution):
    xp, target = execution["xp"], execution["device"]
    host = np.array([1. + 2.j, 3. - 4.j])
    host.flags.writeable = False
    native = sim.asarray(host, xp=xp, device=target)
    np.testing.assert_array_equal(sim.to_numpy(native.conj()), host.conj(), strict=True)
    assert sim.synchronize(native) is native
    # PyTorch arrays must not alias immutable host cache storage.
    if hasattr(native, "detach"):
        native[0] = 100.
        assert host[0] == 1. + 2.j
        native.requires_grad_(True)
        np.testing.assert_array_equal(sim.to_numpy(native), [100., 3. - 4.j])


def test_torch_jit_compiles_each_kernel_as_one_graph():
    """A graph break would leave part of a kernel running eagerly."""
    torch = pytest.importorskip("torch")
    xp, target = sim.array_backend("torch", "cpu")
    frequencies, _ = sim._kernel_grid(64, CONFIG)
    source, area = sim._source_samples(CONFIG)
    build = partial(sim._build_modes, xp=xp, batch_size=CONFIG.source_batch_size,
                    mode_count=CONFIG.mode_count)
    values, modes = sim.coherent_modes(64, CONFIG, xp=xp, device=target)
    calls = (
        (build, (sim.asarray(frequencies, xp=xp, device=target),
                 sim.asarray(source, xp=xp, device=target), area, CONFIG.wavelength_nm,
                 CONFIG.numerical_aperture, CONFIG.medium_index,
                 sim._defocus_coefficient(CONFIG))),
        (partial(sim._propagate, xp=xp), (xp.ones((64, 64), dtype=xp.float64), values, modes)),
    )
    for function, args in calls:
        explanation = torch._dynamo.explain(function)(*args)
        assert explanation.graph_count == 1 and explanation.graph_break_count == 0


@pytest.mark.parametrize("backend, device", [("numpy", "cuda"), ("other", "cpu")])
def test_invalid_backend_selection(backend, device):
    with pytest.raises(ValueError):
        sim.array_backend(backend, device)



def test_torch_path_does_not_import_jax():
    pytest.importorskip("torch")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import numpy, simulator; "
        "xp, device = simulator.array_backend('torch', 'cpu'); "
        "simulator.simulate_aerial_image(numpy.ones((64, 64)), "
        "simulator.OpticalConfig(pixel_size_nm=8.0), xp=xp, device=device); "
        "assert 'jax' not in sys.modules"
    )
    source = str(sim.__file__).rsplit("/", 1)[0]
    subprocess.run([sys.executable, "-c", code, source], check=True)
