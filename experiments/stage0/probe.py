# /// script
# requires-python = ">=3.12,<3.16"
# dependencies = ["numpy==2.5.4", "scipy==1.18.1"]
# ///
"""Import-only probe: which NumPy and SciPy wheels did the installer choose?"""

import importlib.metadata
import json

import numpy as np
import scipy
import scipy.fft
import scipy.linalg

a = np.random.default_rng(0).random((32, 32)) + 1j
h = a @ a.conj().T
assert np.allclose(np.fft.fft2(a), scipy.fft.fft2(a))
assert np.allclose(np.linalg.eigvalsh(h), scipy.linalg.eigvalsh(h))

for module in (np, scipy):
    name = module.__name__
    text = importlib.metadata.distribution(name).read_text("variant.json")
    variants = json.loads(text)["variants"] if text else None
    blas = module.show_config(mode="dicts")["Build Dependencies"]["blas"]
    print(f"{name} {module.__version__} variant={variants} blas={blas['name']}")
