"""Accuracy-gated comparisons of shared simulator backends.

This module measures first-use, resident, and round-trip execution. All optical
work, cache management, and compilation are provided by simulator.py.
"""

from dataclasses import replace
import time

import numpy as np
import simulator as sim
from simulator import DEFAULT_CONFIG, MASKS, PhaseTimer, make_mask

TOLERANCE = {"rtol": 1e-14, "atol": 1e-15}


def errors(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    """Return the largest absolute error and the relative L2 error."""
    norm = float(np.linalg.norm(expected))
    difference = float(np.linalg.norm(actual - expected))
    relative = difference / norm if norm > 0 else difference
    return float(np.max(np.abs(actual - expected))), relative


def check_accuracy(images, references, previous=None) -> dict:
    """Require equivalent float64 images before reporting speed comparisons.

    Retain measured errors, not just a pass/fail flag. The absolute tolerance
    accommodates roundoff near zero in normalized intensity images.
    """
    if not images or len(images) != len(references):
        raise AssertionError("accuracy comparison requires the same nonzero image count")
    differences = []
    for image, reference in zip(images, references, strict=True):
        image, reference = np.asarray(image), np.asarray(reference)
        if image.dtype != np.float64 or reference.dtype != np.float64:
            raise AssertionError("performance comparisons require float64 images")
        if not (np.all(np.isfinite(image)) and np.all(np.isfinite(reference))):
            raise AssertionError("performance comparisons require finite images")
        np.testing.assert_allclose(image, reference, **TOLERANCE, strict=True)
        differences.append(errors(image, reference))
    report = {
        "max_abs_error": max(error[0] for error in differences),
        "relative_l2_error": max(error[1] for error in differences),
        "within_tolerance": True,
        "accuracy_rtol": TOLERANCE["rtol"],
        "accuracy_atol": TOLERANCE["atol"],
    }
    if previous is not None:
        for key in ("max_abs_error", "relative_l2_error"):
            report[key] = max(report[key], previous[key])
    return report



def synchronize(array):
    """Wait for asynchronous arrays without importing a particular backend."""
    if hasattr(array, "block_until_ready"):
        array.block_until_ready()
    return array


def _transfer(arrays, xp, device):
    placed = [synchronize(xp.asarray(array, device=device)) for array in arrays]
    for actual, expected in zip(placed, arrays, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), expected, strict=True)
    return placed


def _images(masks, values, modes, *, xp=np, device=None, jit=False,
            fft_workers=1, round_trip=False):
    timer = PhaseTimer()
    images = []
    start = time.perf_counter()
    for mask in masks:
        if round_trip:
            mask = xp.asarray(mask, device=device)
        image = synchronize(sim.propagate(mask, values, modes, xp=xp, jit=jit,
                                         fft_workers=fft_workers, timer=timer))
        images.append(np.asarray(image) if round_trip else image)
    elapsed = (time.perf_counter() - start) / len(masks)
    return images, elapsed, timer.seconds.get("fft", 0.) / len(masks)


def _median_ms(samples):
    return 1000 * float(np.median(samples))


def benchmark(sizes, repeat, fft_workers, xp, device=None, jit=True):
    """Compare propagation with exactly equal masks and precomputed modes."""
    rows = []
    for size in sizes:
        masks = [make_mask(name, size, DEFAULT_CONFIG.pixel_size_nm, 128., 64.)
                 for name in MASKS]
        sim.clear_mode_cache()
        sim.clear_compilation_cache()
        start = time.perf_counter()
        values, modes = sim.coherent_modes(size, DEFAULT_CONFIG)
        setup = time.perf_counter() - start
        totals, ffts = [], []
        for _ in range(repeat + 1):
            references, total, fft = _images(masks, values, modes, fft_workers=fft_workers)
            totals.append(total)
            ffts.append(fft)

        start = time.perf_counter()
        placed_values, placed_modes = (xp.asarray(a, device=device) for a in (values, modes))
        first = np.asarray(synchronize(sim.propagate(
            xp.asarray(masks[0], device=device), placed_values, placed_modes,
            xp=xp, jit=jit, fft_workers=fft_workers)))
        first_time = time.perf_counter() - start
        accuracy = check_accuracy([first], references[:1])
        # Transfer verification and output checking are outside the timed loops.
        for actual, expected in zip((placed_values, placed_modes), (values, modes)):
            np.testing.assert_array_equal(np.asarray(actual), expected, strict=True)
        placed_masks = _transfer(masks, xp, device)
        resident, round_trip = [], []
        for _ in range(repeat):
            for copying, inputs, times in ((False, placed_masks, resident),
                                           (True, masks, round_trip)):
                images, elapsed, _ = _images(
                    inputs, placed_values, placed_modes, xp=xp, device=device,
                    jit=jit, fft_workers=fft_workers, round_trip=copying)
                times.append(elapsed)
                accuracy = check_accuracy(images, references, accuracy)
        rows.append(dict(size=size, masks=len(masks), modes=len(values),
                         setup_ms=1000 * setup, scipy_ms=_median_ms(totals[1:]),
                         scipy_fft_ms=_median_ms(ffts[1:]),
                         backend_first_image_ms=1000 * first_time,
                         backend_resident_ms=_median_ms(resident),
                         backend_round_trip_ms=_median_ms(round_trip), **accuracy))
    return rows


def focus_sweep(size, focuses, repeat, fft_workers, xp, device=None, jit=True):
    """Compare host, hybrid, and device execution using one sweep body."""
    configs = [replace(DEFAULT_CONFIG, defocus_nm=focus) for focus in focuses]
    mask = make_mask("line-space", size, DEFAULT_CONFIG.pixel_size_nm, 128., 64.)
    placed_mask = _transfer([mask], xp, device)[0]
    sim.clear_compilation_cache()
    rows, reference = [], None
    for name, mode_xp, image_xp in (("numpy", np, np), ("hybrid", np, xp),
                                   ("backend", xp, xp)):
        totals, setups, accuracy = [], [], None
        for _ in range(repeat + 1):
            sim.clear_mode_cache()
            start = time.perf_counter()
            setup, images = 0., []
            for config in configs:
                before_modes = time.perf_counter()
                values, modes = sim.coherent_modes(
                    size, config, xp=mode_xp, device=None if mode_xp is np else device,
                    jit=jit if mode_xp is not np else False)
                values, modes = (synchronize(image_xp.asarray(
                    a, device=None if image_xp is np else device)) for a in (values, modes))
                setup += time.perf_counter() - before_modes
                images.append(np.asarray(sim.propagate(
                    mask if image_xp is np else placed_mask, values, modes,
                    xp=image_xp, jit=jit if image_xp is not np else False,
                    fft_workers=fft_workers)))
            totals.append(time.perf_counter() - start)
            setups.append(setup)
            if reference is None:
                reference = images
            accuracy = check_accuracy(images, reference, accuracy)
        rows.append(dict(pipeline=name, size=size, focus_values=len(configs),
                         first_sweep_ms=1000 * totals[0], sweep_ms=_median_ms(totals[1:]),
                         sweep_min_ms=1000 * min(totals[1:]),
                         sweep_max_ms=1000 * max(totals[1:]),
                         modes_ms=_median_ms(setups[1:]), **accuracy))
    return rows
