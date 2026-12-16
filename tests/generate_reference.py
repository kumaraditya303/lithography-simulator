"""Regenerate reference.npz from the upstream simulator.

Usage: python tests/generate_reference.py PATH/TO/upstream/simulator.py

docs/provenance.md gives the pinned revision. The masks are synthetic and are
not related to the upstream benchmark's data.
"""

import importlib.util
from pathlib import Path
import sys

import numpy as np

# name: (size, pixel size in nm, defocus in nm)
CASES = {
    "random-even": (64, 8.0, 0.0),
    "random-odd": (65, 8.0, 0.0),
    "random-defocus": (64, 8.0, 60.0),
    "random-negative-defocus": (64, 8.0, -35.0),
    "grating": (64, 8.0, 30.0),
    "elbow": (96, 5.0, 45.0),
}


def case_mask(name: str) -> np.ndarray:
    size = CASES[name][0]
    if name.startswith("random"):
        return np.random.default_rng(size).random((size, size))
    mask = np.zeros((size, size))
    if name == "grating":
        mask[:, np.arange(size) % 16 < 8] = 1
    else:  # An L shape, which no transposition or reflection preserves.
        mask[20:70, 30:42] = 1
        mask[58:70, 30:60] = 0.7
    return mask


def load_simulator(path: str):
    spec = importlib.util.spec_from_file_location("upstream_simulator", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    upstream = load_simulator(sys.argv[1])
    images = {
        name: upstream.simulate_aerial_image(
            case_mask(name),
            upstream.OpticalConfig(pixel_size_nm=pixel, defocus_nm=focus),
        )
        for name, (_, pixel, focus) in CASES.items()
    }
    np.savez_compressed(Path(__file__).with_name("reference.npz"), **images)
