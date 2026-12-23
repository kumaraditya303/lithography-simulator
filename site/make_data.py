# /// script
# requires-python = ">=3.12,<3.16"
# dependencies = ["numpy==2.5.4", "scipy==1.18.1", "array-api-compat==1.16.0"]
# ///
"""Write site/data.js: the benchmark results, the frames of the focus slider,
and the TCC and coherent modes shown with the steps of the simulation.

Each built-in mask is simulated at 16 focus values on a 512 px field. The
images are stored at 64 x 64 (8 nm per pixel), which is enough because the lens
passes no detail finer than about 38 nm.

    uv run --python 3.13 site/make_data.py
"""

from __future__ import annotations

import base64
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import scipy.fft

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import simulator
from simulator import DEFAULT_CONFIG, MASKS, image_metrics, make_mask, simulate_aerial_image

SIZE, SHRINK = 512, 8
FOCUS_NM = [10.0 * step for step in range(16)]


def shrink(image: np.ndarray) -> np.ndarray:
    side = SIZE // SHRINK
    return image.reshape(side, SHRINK, side, SHRINK).mean(axis=(1, 3))


def encode(image: np.ndarray, peak: float) -> str:
    # Transposed so that rows of the stored image run down the screen.
    pixels = np.rint(255 * shrink(image).T[::-1] / peak).astype(np.uint8)
    return base64.b64encode(pixels.tobytes()).decode()


def encode_raw(pixels: np.ndarray) -> str:
    """Encode values already scaled to 0..1, row by row as stored."""
    return base64.b64encode(np.rint(255 * np.clip(pixels, 0, 1)).astype(np.uint8).tobytes()).decode()


def optics() -> dict:
    """The TCC magnitude on a log scale, and the amplitude of the first four modes."""
    frequencies, _ = simulator._kernel_grid(SIZE, DEFAULT_CONFIG)
    tcc = simulator._assemble_tcc(frequencies, DEFAULT_CONFIG, simulator.PhaseTimer())
    magnitude = np.log10(np.maximum(abs(tcc) / abs(tcc).max(), 1e-3)) / 3 + 1
    _, modes = simulator.coherent_modes(SIZE, DEFAULT_CONFIG)
    half, window = modes.shape[-1] // 2, 256
    centre = slice(SIZE // 2 - half, SIZE // 2 + half + 1)
    crop = slice(SIZE // 2 - window // 2, SIZE // 2 + window // 2)
    kernels = []
    for mode in modes[:4]:
        padded = np.zeros((SIZE, SIZE), dtype=complex)
        padded[centre, centre] = mode
        kernel = abs(scipy.fft.fftshift(scipy.fft.ifft2(scipy.fft.ifftshift(padded))))[crop, crop]
        kernel = kernel.reshape(64, 4, 64, 4).mean(axis=(1, 3))
        kernels.append(encode_raw(kernel.T[::-1] / kernel.max()))
    return {"tcc_side": len(tcc), "tcc": encode_raw(magnitude), "mode_side": 64, "modes": kernels}


def main() -> None:
    masks = {}
    for name in MASKS:
        mask = make_mask(name, SIZE, DEFAULT_CONFIG.pixel_size_nm, 128.0, 64.0)
        images = [
            simulate_aerial_image(mask, replace(DEFAULT_CONFIG, defocus_nm=focus))
            for focus in FOCUS_NM
        ]
        peak = max(float(image.max()) for image in images)
        masks[name] = {
            "peak": round(peak, 4),
            "mask": encode(mask, 1.0),
            "frames": [encode(image, peak) for image in images],
            "contrast": [
                round(image_metrics(image, 0.3)["michelson_contrast"], 4)
                for image in images
            ],
        }
    data = {
        "benchmark": json.loads((ROOT / "docs" / "data" / "benchmark.json").read_text()),
        "field_nm": SIZE * DEFAULT_CONFIG.pixel_size_nm,
        "side": SIZE // SHRINK,
        "focus_nm": FOCUS_NM,
        "masks": masks,
        "optics": optics(),
    }
    target = Path(__file__).with_name("data.js")
    target.write_text(
        "// Written by make_data.py. Do not edit.\n"
        f"const DEMO = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n"
    )
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
