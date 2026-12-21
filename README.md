# Computational lithography with wheel variants

[`src/simulator.py`](src/simulator.py) simulates the image that a photomask
projects onto a wafer, and [`src/lithography.py`](src/lithography.py) is its
command line. It is a small, real NumPy and SciPy workload, used here to try out
[wheel variants](https://peps.python.org/pep-0825/) in uv.

![A mask of 64 nm contact holes, and its aerial image at best focus and 120 nm out of focus](docs/images/aerial-image.png)

The [notebook](notebooks/lithography.ipynb) walks through the workflow with
figures: the mask, the light source, the coherent modes, the aerial image, a
focus sweep, and cold against warm runs.

```sh
uv run --python 3.13 src/lithography.py
uv run --python 3.13 src/lithography.py --benchmark
uv run --python 3.13 src/lithography.py --size 1024 --mask contacts \
  --focus-nm -60 0 60 --output-dir results/demo --preview
uv run --python 3.13 src/lithography.py --self-test
uv run --python 3.13 src/lithography.py --describe-environment
```

The dependencies are listed at the top of `src/lithography.py`, and
[`uv.toml`](uv.toml) makes uv take NumPy and SciPy from the experimental
WheelNext variant index. It needs uv 0.13.16 or later. The output names the
variant of each package.

- **Python:** the variant index has wheels for CPython 3.12 to 3.15 but none
  for free-threaded builds, so name a regular interpreter with `--python` if
  uv would otherwise pick a free-threaded one.
- **Ordinary PyPI wheels:** add `--no-config --reinstall`. uv reuses the
  script's environment without checking which wheels it holds, so `--reinstall`
  is needed on the first run after switching in either direction.

## Benchmark

`--benchmark` times four fixed cases and prints the median of `--repeat` (5)
runs, with the time spent building the TCC (NumPy's BLAS), in the eigensolve
(SciPy's LAPACK) and in FFTs.

```sh
uv run --python 3.13 --reinstall src/lithography.py --benchmark              # variants
uv run --python 3.13 --no-config --reinstall src/lithography.py --benchmark  # PyPI
```

### One shared OpenBLAS

PyPI's NumPy and SciPy wheels each bundle their own OpenBLAS, and each starts
its own thread pool. The TCC and the eigensolve alternate between the two
pools.

`x8664v3_openblas64` variant wheels of NumPy 2.5.4 and SciPy 1.18.1 were built
from the WheelNext forks for this comparison. They bundle no OpenBLAS: both
load the library in the `scipy-openblas64` wheel, so the process has one
OpenBLAS and one thread pool. The wheels are not published and the build
scripts are not in this repository.

AMD Ryzen Threadripper 3970X (32 cores, 64 threads, AVX2, no AVX-512), Linux
6.8, CPython 3.13.18, 21 December 2026, default thread settings, one FFT
worker. Total time in milliseconds, median of two runs (`--repeat 2`):

| Case | PyPI | Index `openblas` variant | Shared OpenBLAS variant | Shared against PyPI |
|---|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px, cold | 3418 | 3242 | 1891 | 1.8× |
| One image, 1024 px, cold | 876 | 877 | 627 | 1.4× |
| One image, 1024 px, warm | 447 | 467 | 383 | 1.2× |
| One image, 2048 px, cold | 5020 | 5378 | 4947 | 1.0× |

- **The focus sweep is 1.8× faster** with one shared OpenBLAS, and its
  eigensolves take 132 ms instead of 1173 ms.
- **The cold 1024 px image is 1.4× faster.** The 2048 px image is not faster.
- **The process has 127 threads instead of 190.** One OpenBLAS (0.3.34.106.0)
  is loaded instead of two.
- **The index's `openblas` variant is not faster than PyPI.** It bundles the
  same two OpenBLAS libraries, and its differences from PyPI (5% faster to 7%
  slower) have no consistent direction.
- **The warm case is 1.2× faster**, from FFT time (170 ms against 245 ms). It
  uses no BLAS, and the cause has not been looked into.
- **Each column is one process with two runs per case**, on a host other users
  were also using, so differences under about 10% are noise. A run on 19
  December gave 1.7× and 1.5× for the first two cases. One further run of the
  shared OpenBLAS wheels that day took over three minutes instead of under
  one; the cause is not known.

How the wheels are built is in the
[report](docs/variant-benchmark.md#3-benchmark-one-shared-openblas).

## The model

The mask is illuminated at 193 nm through an immersion lens (NA 1.35) by four
off-axis source poles. The script:

1. builds the transmission cross-coefficient (TCC) matrix, using BLAS;
2. finds its leading 24 eigenvectors, the coherent modes, using SciPy's LAPACK;
3. filters the mask with each mode, using SciPy's complex 2-D FFTs, and sums the
   intensities.

Intensity is relative to a fully clear mask. "Michelson contrast" is
`(max - min) / (max + min)` over the whole image, and the area fraction counts
pixels at or above `--threshold`.

The settings are nominal. There is no resist or etch model, and nothing is
calibrated to a real process. The field is periodic, so features at one edge
affect the opposite edge. Built-in masks are clear features on an opaque field,
and the script warns if the pitch does not divide the field.

## Output

Files are only written with `--output-dir`, which must be new or empty:

| File | Contents |
|---|---|
| `mask.npy`, `aerial-NNN.npy` | Mask, and one float64 image per focus value |
| `summary.json` | Settings and metrics |
| `timings.json` | Every timed run, by phase, and whether its modes were cached |
| `environment.json` | Python, packages, variants and BLAS configuration (includes local paths) |
| `aerial-NNN.pgm` | With `--preview`: 8-bit image, scaled so its maximum is white |

The first run at each focus value is cold: it builds the modes. `--repeat` adds
warm runs, and `--warmup` discards initial ones. Runs estimated to need more than
`--max-memory-gib` (4) are refused. 1024 pixels used about 0.25 GiB and 2048
about 1.6 GiB.

## Tests

```sh
uv run --python 3.13 --no-project --with numpy==2.5.4 --with scipy==1.18.1 \
  --with pytest python -m pytest tests
```

## Notebook

```sh
uv run --python 3.13 --with numpy==2.5.4 --with scipy==1.18.1 \
  --with matplotlib --with jupyterlab jupyter lab notebooks/lithography.ipynb
```

The notebook is committed with its output, so it can be read on GitHub without
running it. The figure at the top of this page is one of its outputs.

## More

- [Report](docs/variant-benchmark.md): the workflow, what wheel variants change
  for it, and the shared OpenBLAS benchmark.
- [Feedback on wheel variants in uv](docs/uv-feedback.md): what got in the way
  while running this script.
- [Provenance](docs/provenance.md): the optical model is adapted from
  Terminal-Bench-Science under the Apache License 2.0.
