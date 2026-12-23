"""Compare each shared backend to the frozen pre-refactor NumPy implementation."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from generate_reference import CASES, case_mask
from reference_impl import simulator as reference
import simulator as sim

TOLERANCE = {"rtol": 1e-14, "atol": 1e-15}


@pytest.fixture(autouse=True)
def cold_caches():
    reference.clear_mode_cache()
    sim.clear_mode_cache()


@pytest.fixture(params=[
    pytest.param(("numpy", "cpu", False), id="numpy"),
    pytest.param(("torch", "cpu", False), id="torch-cpu-eager"),
    pytest.param(("torch", "cpu", True), id="torch-cpu-jit"),
    pytest.param(("torch", "cuda", False), id="torch-cuda-eager"),
    pytest.param(("torch", "cuda", True), id="torch-cuda-jit"),
    pytest.param(("jax", "cpu", False), id="jax-cpu-eager"),
    pytest.param(("jax", "cpu", True), id="jax-cpu-jit"),
    pytest.param(("jax", "cuda", False), id="jax-cuda-eager"),
    pytest.param(("jax", "cuda", True), id="jax-cuda-jit"),
])
def execution(request):
    backend, device, jit = request.param
    if backend != "numpy":
        pytest.importorskip(backend)
    try:
        xp, target = sim.array_backend(backend, device)
    except RuntimeError as error:
        if device != "cuda":
            raise
        pytest.skip(str(error))
    return {"xp": xp, "device": target, "jit": jit}


@pytest.mark.parametrize("name", CASES)
def test_shared_backends_match_original(name, execution):
    _, pixel, focus = CASES[name]
    settings = {"pixel_size_nm": pixel, "defocus_nm": focus}
    mask = case_mask(name)
    expected = reference.simulate_aerial_image(mask, reference.OpticalConfig(**settings))
    actual = sim.simulate_aerial_image(mask, sim.OpticalConfig(**settings), **execution)
    np.testing.assert_allclose(actual, expected, **TOLERANCE, strict=True)


@pytest.mark.parametrize("name", CASES)
def test_original_matches_stored_upstream_images(name):
    _, pixel, focus = CASES[name]
    config = reference.OpticalConfig(pixel_size_nm=pixel, defocus_nm=focus)
    actual = reference.simulate_aerial_image(case_mask(name), config)
    with np.load(Path(__file__).with_name("reference.npz")) as stored:
        np.testing.assert_allclose(actual, stored[name], **TOLERANCE, strict=True)


def test_original_cli_uses_original_simulator(tmp_path):
    script = Path(reference.__file__).with_name("lithography.py")
    output = tmp_path / "reference-run"
    subprocess.run(
        [sys.executable, str(script), "--size", "64", "--pixel-size-nm", "8",
         "--focus-nm", "60", "--output-dir", str(output)],
        check=True, capture_output=True, text=True,
    )
    summary = json.loads((output / "summary.json").read_text())
    result, = summary["results"]
    expected = reference.simulate_aerial_image(
        np.load(output / "mask.npy"),
        reference.OpticalConfig(pixel_size_nm=8., defocus_nm=60.),
    )
    np.testing.assert_array_equal(np.load(output / result["aerial"]), expected, strict=True)
