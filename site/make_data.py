# /// script
# requires-python = ">=3.12,<3.16"
# dependencies = ["numpy==2.5.4", "scipy==1.18.1"]
# ///
"""Write site/data.js: the benchmark results and the frames of the focus slider.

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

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
    }
    target = Path(__file__).with_name("data.js")
    target.write_text(
        "// Written by make_data.py. Do not edit.\n"
        f"const DEMO = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n"
    )
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
