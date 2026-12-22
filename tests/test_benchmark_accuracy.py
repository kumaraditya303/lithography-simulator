"""Accuracy gates for comparisons of the shared NumPy and JAX kernels."""

import numpy as np
import pytest

import benchmarks as bench
import simulator as sim


def test_accuracy_reports_roundoff_and_rejects_drift():
    reference = np.array([[0., 1.], [2., 3.]])
    actual = reference.copy()
    actual[0, 1] = np.nextafter(1., 2.)
    report = bench.check_accuracy([actual], [reference])
    assert report["accuracy_rtol"] == 1e-14
    assert report["accuracy_atol"] == 1e-15
    assert report["max_abs_error"] == actual[0, 1] - reference[0, 1]
    assert report["relative_l2_error"] > 0
    assert report["within_tolerance"]
    assert bench.check_accuracy([reference], [reference], report) == report

    # This would pass the previous rtol=1e-8 check, but must not be timed
    # as numerically equivalent by the stricter benchmark.
    actual[0, 1] += 1e-10
    with pytest.raises(AssertionError):
        bench.check_accuracy([actual], [reference])


@pytest.mark.parametrize("actual", [
    np.ones((2, 2), dtype=np.float32),
    np.ones((2, 1)),
    np.full((2, 2), np.nan),
    np.full((2, 2), np.inf),
])
def test_accuracy_rejects_invalid_comparisons(actual):
    with pytest.raises(AssertionError):
        bench.check_accuracy([actual], [np.ones((2, 2))])


def test_accuracy_requires_all_images():
    with pytest.raises(AssertionError):
        bench.check_accuracy([], [])
    with pytest.raises(AssertionError):
        bench.check_accuracy([np.ones((2, 2))], [])


@pytest.fixture(params=["cpu", "cuda"])
def device(request, monkeypatch):
    pytest.importorskip("jax")
    # Same physical field as the default 512-pixel benchmark, on a small grid.
    monkeypatch.setattr(bench, "DEFAULT_CONFIG", sim.OpticalConfig(pixel_size_nm=8.))
    try:
        return sim.array_backend("jax", request.param)
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("jit", [True, False])
def test_benchmark_checks_identical_inputs_and_accurate_outputs(device, jit):
    rows = bench.benchmark([64], 1, 1, *device, jit=jit)
    assert len(rows) == 1
    row = rows[0]
    assert row["masks"] == len(sim.MASKS)
    assert row["modes"] == sim.DEFAULT_CONFIG.mode_count
    assert row["within_tolerance"]
    assert row["accuracy_rtol"] == 1e-14
    assert row["scipy_ms"] > 0 and row["backend_resident_ms"] > 0


def test_benchmark_does_not_report_speed_for_wrong_results(device, monkeypatch):
    original = sim.propagate

    def corrupted(*args, **kwargs):
        return original(*args, **kwargs) + (1e-5 if kwargs.get("xp") is not np else 0)

    monkeypatch.setattr(sim, "propagate", corrupted)
    with pytest.raises(AssertionError):
        bench.benchmark([64], 1, 1, *device, jit=True)


def test_focus_sweep_checks_independently_built_modes(device):
    rows = bench.focus_sweep(64, (0., 60.), 1, 1, *device, jit=True)
    assert len(rows) == 3
    for row in rows:
        assert row["within_tolerance"]
        assert row["accuracy_rtol"] == 1e-14
        assert row["focus_values"] == 2
        assert row["sweep_ms"] > 0
