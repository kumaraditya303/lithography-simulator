# /// script
# requires-python = ">=3.12,<3.16"
# dependencies = ["numpy==2.5.4", "scipy==1.18.1", "jax==0.12.2"]
# ///
"""Compare the SciPy and JAX propagation of the aerial-image simulator.

The coherent modes are built once on the CPU by simulator.py. Both backends
then image the same masks through the same modes. --focus-sweep also times
building the modes with JAX. This script only asks for
plain "jax": whether a CUDA plugin is installed with it is decided by the
installer, and --device only chooses among what is installed.

Run "uv run src/lithography_jax.py --help" for the options. lithography.py is
the NumPy and SciPy command line and does not need JAX.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import sys
import time

import numpy as np

from lithography import (
    SELF_TEST_REFERENCE,
    _describe_distribution,
    describe_environment,
)
from simulator import (
    DEFAULT_CONFIG,
    MASKS,
    OpticalConfig,
    PhaseTimer,
    _cached_modes,
    clear_mode_cache,
    image_metrics,
    make_mask,
    propagate,
    simulate_aerial_image,
)
import simulator_jax

TOLERANCE = {"rtol": 1e-8, "atol": 1e-10}


def describe() -> dict:
    report = describe_environment()
    report["packages"]["jax"] = _describe_distribution("jax")
    report["jax"] = simulator_jax.describe_jax()
    report["thread_environment"]["CUDA_VISIBLE_DEVICES"] = os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )
    return report


def _summary(report: dict, device, note: str) -> list[str]:
    jax = report["jax"]
    variant = report["packages"]["jax"]["variant"]
    label = (
        "ordinary wheel" if variant is None else f"variant {list(variant['variants'])}"
    )
    plugins = [
        f"{name} {version}"
        for name, version in jax["versions"].items()
        if name.endswith("plugin") and version
    ]
    return [
        f"Python {report['python']['version'].split()[0]}, "
        f"numpy {report['packages']['numpy']['version']}, "
        f"scipy {report['packages']['scipy']['version']}",
        f"jax {jax['versions']['jax']} ({label}), jaxlib {jax['versions']['jaxlib']}, "
        f"CUDA plugin: {', '.join(plugins) or 'none'}",
        f"JAX devices: {', '.join(jax['cpu_devices'] + jax['cuda_devices'])}; "
        f"x64 {'on' if jax['x64_enabled'] else 'off'}",
        f"Using {device} ({note})",
    ]


def errors(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    """Return the largest absolute error and the relative L2 error."""
    norm = float(np.linalg.norm(expected))
    difference = float(np.linalg.norm(actual - expected))
    relative = difference / norm if norm > 0 else difference
    return float(np.max(np.abs(actual - expected))), relative


def self_test(device: str, jit: bool) -> list[str]:
    """Check JAX against SciPy on whole images and return what passed."""
    config = OpticalConfig(pixel_size_nm=8.0)
    size = 64
    rows, columns = np.indices((size, size))
    mask = ((3 * rows + 5 * columns + rows * columns) % 17) / 16
    passed = []

    def check(description: str, actual, expected) -> None:
        if not np.allclose(actual, expected, **TOLERANCE):
            raise AssertionError(f"self-test failed: {description}")
        passed.append(description)

    def jax_image(mask, config):
        image = simulator_jax.simulate_aerial_image(
            mask, config, device=device, jit=jit
        )
        if image.dtype != np.float64:
            raise AssertionError(f"JAX returned {image.dtype}, not float64")
        return image

    for focus in SELF_TEST_REFERENCE:
        focused = replace(config, defocus_nm=focus)
        check(
            f"matches SciPy at {focus:g} nm defocus",
            jax_image(mask, focused),
            simulate_aerial_image(mask, focused),
        )
    image = jax_image(mask, config)
    check("zero mask", jax_image(np.zeros_like(mask), config), 0.0)
    check("open field", jax_image(np.ones_like(mask), config), 1.0)
    check("amplitude scaling", jax_image(0.5 * mask, config), 0.25 * image)
    shifted = jax_image(np.roll(mask, (3, 10), (0, 1)), config)
    check("translation equivariance", shifted, np.roll(image, (3, 10), (0, 1)))
    odd = np.random.default_rng(7).random((65, 65))
    check("odd grid size", jax_image(odd, config), simulate_aerial_image(odd, config))
    return passed


def _median_ms(samples: list[float]) -> float:
    return 1000 * float(np.median(samples))


def benchmark(sizes, repeat: int, fft_workers: int, device, jit: bool) -> list[dict]:
    """Time propagation of several masks through one set of modes.

    Every JAX timer stops after jax.block_until_ready or a copy to NumPy,
    because JAX returns before the device has finished.
    """
    jax = simulator_jax._jax()
    rows = []
    for size in sizes:
        pixel = DEFAULT_CONFIG.pixel_size_nm
        masks = [make_mask(name, size, pixel, 128.0, 64.0) for name in MASKS]
        clear_mode_cache()
        simulator_jax.clear_device_cache()
        start = time.perf_counter()
        prepared = _cached_modes(size, DEFAULT_CONFIG)
        setup = time.perf_counter() - start
        values, modes = prepared.values, prepared.modes

        references, scipy_total, scipy_fft = [], [], []
        for index in range(repeat + 1):
            timer = PhaseTimer()
            start = time.perf_counter()
            images = [
                propagate(mask, values, modes, fft_workers=fft_workers, timer=timer)
                for mask in masks
            ]
            if index:  # the first pass is a warm-up
                scipy_total.append((time.perf_counter() - start) / len(masks))
                scipy_fft.append(timer.seconds["fft"] / len(masks))
            references = images

        # First image: copy the modes and one mask, compile, run, copy back.
        start = time.perf_counter()
        on_device = simulator_jax.put_modes(values, modes, size, device)
        first = np.asarray(
            simulator_jax.propagate(
                simulator_jax.put_mask(masks[0], device), on_device, jit=jit
            )
        )
        first_image = time.perf_counter() - start

        # Resident: inputs and results stay on the device.
        device_masks = [simulator_jax.put_mask(mask, device) for mask in masks]
        jax.block_until_ready(device_masks)
        resident, round_trip, images = [], [], [first]
        for _ in range(repeat):
            start = time.perf_counter()
            for mask in device_masks:
                jax.block_until_ready(simulator_jax.propagate(mask, on_device, jit=jit))
            resident.append((time.perf_counter() - start) / len(masks))
            # Round trip: each mask comes from the host and its image returns.
            start = time.perf_counter()
            images = [
                np.asarray(
                    simulator_jax.propagate(
                        simulator_jax.put_mask(mask, device), on_device, jit=jit
                    )
                )
                for mask in masks
            ]
            round_trip.append((time.perf_counter() - start) / len(masks))

        worst = [
            errors(image, reference) for image, reference in zip(images, references)
        ]
        rows.append(
            {
                "size": size,
                "masks": len(masks),
                "modes": len(values),
                "setup_ms": 1000 * setup,
                "scipy_ms": _median_ms(scipy_total),
                "scipy_fft_ms": _median_ms(scipy_fft),
                "jax_first_image_ms": 1000 * first_image,
                "jax_resident_ms": _median_ms(resident),
                "jax_round_trip_ms": _median_ms(round_trip),
                "max_abs_error": max(error[0] for error in worst),
                "relative_l2_error": max(error[1] for error in worst),
                "within_tolerance": all(
                    np.allclose(image, reference, **TOLERANCE)
                    for image, reference in zip(images, references)
                ),
            }
        )
    return rows


def focus_sweep(
    size: int, focuses, repeat: int, fft_workers: int, device, jit: bool
) -> list[dict]:
    """Time a focus sweep, which builds new modes for every focus value.

    Three pipelines image the same mask: SciPy for everything, SciPy modes
    with JAX propagation, and JAX for both. Each sweep starts with no cached
    modes. The first JAX sweep also compiles.
    """
    configs = [replace(DEFAULT_CONFIG, defocus_nm=focus) for focus in focuses]
    mask = make_mask("line-space", size, DEFAULT_CONFIG.pixel_size_nm, 128.0, 64.0)
    device_mask = simulator_jax.put_mask(mask, device)

    def scipy_sweep():
        clear_mode_cache()
        setup, images = 0.0, []
        for config in configs:
            images.append(simulate_aerial_image(mask, config, fft_workers=fft_workers))
            setup += sum(_cached_modes(size, config).build_seconds.values())
        return setup, images

    def hybrid_sweep():
        clear_mode_cache()
        setup, images = 0.0, []
        for config in configs:
            start = time.perf_counter()
            prepared = _cached_modes(size, config)
            on_device = simulator_jax.put_modes(
                prepared.values, prepared.modes, size, device
            )
            setup += time.perf_counter() - start
            images.append(
                np.asarray(simulator_jax.propagate(device_mask, on_device, jit=jit))
            )
        return setup, images

    def jax_sweep():
        setup, images = 0.0, []
        for config in configs:
            start = time.perf_counter()
            on_device = simulator_jax.build_modes(size, config, device)
            setup += time.perf_counter() - start
            images.append(
                np.asarray(simulator_jax.propagate(device_mask, on_device, jit=jit))
            )
        return setup, images

    rows, reference = [], None
    pipelines = (
        ("SciPy modes, SciPy propagation", scipy_sweep),
        ("SciPy modes, JAX propagation", hybrid_sweep),
        ("JAX modes, JAX propagation", jax_sweep),
    )
    for name, sweep in pipelines:
        totals, setups, images = [], [], []
        for _ in range(repeat + 1):
            start = time.perf_counter()
            setup, images = sweep()
            totals.append(time.perf_counter() - start)
            setups.append(setup)
        reference = reference or images
        worst = [errors(image, expected) for image, expected in zip(images, reference)]
        rows.append(
            {
                "pipeline": name,
                "size": size,
                "focus_values": len(configs),
                "first_sweep_ms": 1000 * totals[0],
                "sweep_ms": _median_ms(totals[1:]),
                "sweep_min_ms": 1000 * min(totals[1:]),
                "sweep_max_ms": 1000 * max(totals[1:]),
                "modes_ms": _median_ms(setups[1:]),
                "max_abs_error": max(error[0] for error in worst),
                "within_tolerance": all(
                    np.allclose(image, expected, **TOLERANCE)
                    for image, expected in zip(images, reference)
                ),
            }
        )
    return rows


def _print_focus_sweep(rows: list[dict], args: argparse.Namespace) -> None:
    print(
        f"\nFocus sweep, {rows[0]['focus_values']} x {rows[0]['size']} px, new modes "
        f"for every focus value. Milliseconds per sweep,\nmedian of {args.repeat} "
        f"after the first; SciPy FFT workers={args.fft_workers}"
    )
    print(
        f"{'pipeline':32}{'first':>9}{'sweep':>9}{'min':>9}{'max':>9}"
        f"{'modes':>9}{'max abs err':>13}"
    )
    for row in rows:
        print(
            f"{row['pipeline']:32}{row['first_sweep_ms']:9.1f}{row['sweep_ms']:9.1f}"
            f"{row['sweep_min_ms']:9.1f}{row['sweep_max_ms']:9.1f}"
            f"{row['modes_ms']:9.1f}{row['max_abs_error']:13.1e}"
        )
    print(
        "first: the first sweep, which for JAX includes compilation.\n"
        "modes: the part of a sweep spent building the modes (TCC, eigensolve, "
        "and copies to the device)."
    )


def _print_benchmark(rows: list[dict], args: argparse.Namespace) -> None:
    print(
        f"\nMilliseconds per image, median of {args.repeat} passes over "
        f"{rows[0]['masks']} masks; SciPy FFT workers={args.fft_workers}; "
        f"JAX {'jit' if args.jit else 'eager'}"
    )
    print(
        f"{'size':>6}{'setup':>9}{'scipy':>9}{'(fft)':>9}{'jax first':>11}"
        f"{'jax':>9}{'jax+copy':>10}{'max abs err':>13}{'rel L2 err':>12}"
    )
    for row in rows:
        print(
            f"{row['size']:6d}{row['setup_ms']:9.1f}{row['scipy_ms']:9.1f}"
            f"{row['scipy_fft_ms']:9.1f}{row['jax_first_image_ms']:11.1f}"
            f"{row['jax_resident_ms']:9.1f}{row['jax_round_trip_ms']:10.1f}"
            f"{row['max_abs_error']:13.1e}{row['relative_l2_error']:12.1e}"
        )
    print(
        "setup: TCC and eigensolve on the CPU, once per size (not in the other "
        "columns).\nscipy: whole propagation; (fft) is the part inside scipy.fft.\n"
        "jax first: copy modes and mask, compile, run, copy the image back.\n"
        "jax: inputs and result stay on the device. jax+copy: mask in, image out."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lithography_jax.py",
        description="Compare SciPy and JAX propagation of the aerial-image simulator.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--self-test", action="store_true", help="check JAX against SciPy"
    )
    actions.add_argument(
        "--describe-environment",
        action="store_true",
        help="print package, wheel variant and JAX device evidence as JSON",
    )
    actions.add_argument(
        "--benchmark", action="store_true", help="time repeated masks on both backends"
    )
    actions.add_argument(
        "--focus-sweep",
        action="store_true",
        help="time a 16-value focus sweep at --size, with modes built by SciPy or JAX",
    )
    parser.add_argument(
        "--device",
        choices=simulator_jax.DEVICES,
        default="auto",
        help="JAX device: cuda fails without a GPU, auto falls back to cpu (auto)",
    )
    parser.add_argument(
        "--no-jit", dest="jit", action="store_false", help="run JAX without jit"
    )
    parser.add_argument("--mask", choices=MASKS, default="line-space")
    parser.add_argument("--size", type=int, default=512, help="grid size (512)")
    parser.add_argument("--focus-nm", type=float, default=0.0)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[512, 1024], help="benchmark grids"
    )
    parser.add_argument("--repeat", type=int, default=5, help="benchmark passes (5)")
    parser.add_argument("--fft-workers", type=int, default=1, help="for SciPy (1)")
    parser.add_argument("--json", action="store_true", help="benchmark rows as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.describe_environment:
        print(json.dumps(describe(), indent=2))
        return 0
    try:
        device, note = simulator_jax.select_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    report = describe()
    if not args.json:
        print("\n".join(_summary(report, device, note)))
    if args.self_test:
        for description in self_test(args.device, args.jit):
            print(f"ok  {description}")
        return 0
    if args.benchmark:
        rows = benchmark(args.sizes, args.repeat, args.fft_workers, device, args.jit)
        if args.json:
            result = {"device": str(device), "device_note": note, "jit": args.jit}
            print(json.dumps(result | {"environment": report, "rows": rows}, indent=2))
        else:
            _print_benchmark(rows, args)
        return 0

    if args.focus_sweep:
        focuses = tuple(10.0 * index for index in range(16))
        rows = focus_sweep(
            args.size, focuses, args.repeat, args.fft_workers, device, args.jit
        )
        if args.json:
            result = {"device": str(device), "device_note": note, "jit": args.jit}
            print(json.dumps(result | {"environment": report, "rows": rows}, indent=2))
        else:
            _print_focus_sweep(rows, args)
        return 0

    config = replace(DEFAULT_CONFIG, defocus_nm=args.focus_nm)
    mask = make_mask(args.mask, args.size, config.pixel_size_nm, 128.0, 64.0)
    reference = simulate_aerial_image(mask, config, fft_workers=args.fft_workers)
    image = simulator_jax.simulate_aerial_image(
        mask, config, device=args.device, jit=args.jit
    )
    metrics = image_metrics(image, 0.3)
    absolute, relative = errors(image, reference)
    print(
        f"Mask {args.mask}, {args.size} x {args.size} pixels, "
        f"focus {args.focus_nm:+g} nm\n"
        f"  intensity min {metrics['intensity_min']:.4f}, "
        f"max {metrics['intensity_max']:.4f}, "
        f"Michelson contrast {metrics['michelson_contrast']:.4f}\n"
        f"  JAX against SciPy: max abs error {absolute:.1e}, "
        f"relative L2 error {relative:.1e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
