"""Report the BLAS libraries and thread pools that NumPy and SciPy load.

Run with an environment's own Python; needs threadpoolctl. Linux only: it
counts threads in /proc/self/task.
"""

import importlib.metadata
import json
import os
from pathlib import Path


def thread_count():
    return len(os.listdir("/proc/self/task"))


before = thread_count()
import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

print(f"CPUs: {os.cpu_count()}; OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}")
for name in ("numpy", "scipy"):
    text = importlib.metadata.distribution(name).read_text("variant.json")
    label = ", ".join(json.loads(text)["variants"]) if text else "none (ordinary wheel)"
    print(f"{name} variant: {label}")
    module = np if name == "numpy" else scipy
    blas = module.show_config(mode="dicts")["Build Dependencies"]["blas"]
    built_against = Path(blas.get("lib directory", "unknown")).parent.name
    print(
        f"  built against {built_against}, has ilp64: {blas.get('has ilp64', 'not reported')}"
    )
print(f"threads: {before} before import, {thread_count()} after importing numpy and scipy")
a = np.random.default_rng(0).random((500, 500))
a @ a
scipy.linalg.lu_factor(a)
print(f"threads after a NumPy and a SciPy BLAS call: {thread_count()}")
for pool in threadpool_info():
    print(
        f"  {Path(pool['filepath']).parent.name}/{Path(pool['filepath']).name}: "
        f"{pool['internal_api']} {pool['version']}, {pool['threading_layer']}, "
        f"{pool['num_threads']} threads"
    )
with threadpool_limits(1):
    pools = [pool["num_threads"] for pool in threadpool_info()]
print(f"threadpool_limits(1) applies to {len(pools)} pools: {pools}")
