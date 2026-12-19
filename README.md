# Computational lithography with wheel variants

[`src/simulator.py`](src/simulator.py) simulates the image that a photomask
projects onto a wafer, and [`src/lithography.py`](src/lithography.py) is its
command line. It is a small, real NumPy and SciPy workload, used here to try out
[wheel variants](https://peps.python.org/pep-0825/) in uv.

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
OPENBLAS_NUM_THREADS=32 uv run --python 3.13 src/lithography.py --benchmark  # fewer threads
```

Results on an AMD Ryzen Threadripper 3970X (32 cores, 64 threads, AVX2, no
AVX-512), Linux 6.8, uv 0.13.16, CPython 3.13.18, NumPy 2.5.4, SciPy 1.18.1,
18 December 2026. Each figure is the median of three interleaved processes, in
milliseconds, with one FFT worker. uv selected the `openblas` variant of both
packages.

| Case | PyPI, default | Variant, default | PyPI, 32 threads | Variant, 32 threads |
|---|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px, cold | 3394 | 3283 | 2221 | 2225 |
| One image, 1024 px, cold | 921 | 927 | 728 | 730 |
| One image, 1024 px, warm | 499 | 502 | 519 | 506 |
| One image, 2048 px, cold | 5483 | 5450 | 4997 | 4920 |

Eigensolve time alone, same runs:

| Case | PyPI, default | Variant, default | PyPI, 32 threads | Variant, 32 threads |
|---|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px | 1146 | 1001 | 132 | 150 |
| One image, 1024 px | 251 | 236 | 75 | 76 |
| One image, 2048 px | 1257 | 1269 | 923 | 880 |

- **The variant wheels are no faster than PyPI's here.** The `openblas` variant
  bundles the same OpenBLAS releases as the PyPI wheels, and no x86-64-v3 build
  exists. The only CPU-specific variant is x86-64-v4 with MKL, which this CPU
  cannot run.
- **Default thread settings are slower than 32 threads in every cold case.**
  NumPy and SciPy each bundle their own OpenBLAS, and each starts a pool of 64
  threads (190 threads in the process, 126 with the limit). The TCC and the
  eigensolve alternate between the two pools, and the eigensolves of the focus
  sweep take about eight times longer at the defaults. This is the same for
  PyPI and variant wheels.
- **Warm runs are unaffected**, because they use no BLAS.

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

## More

- [Report](docs/variant-benchmark.md): the workflow, what wheel variants change
  for it, and Accelerate against OpenBLAS on an Apple M4.
- [Feedback on wheel variants in uv](docs/uv-feedback.md): what got in the way
  while running this script.
- [Provenance](docs/provenance.md): the optical model is adapted from
  Terminal-Bench-Science under the Apache License 2.0.
