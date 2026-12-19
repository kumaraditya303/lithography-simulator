# Computational lithography with wheel variants

A small lithography simulator is used here to try out wheel variants in uv
with numpy and scipy. This report describes the workload, what wheel variants
change for it, the benchmark results so far, and the problems found in uv.

## 1. The lithography workflow

Chips are printed by shining light through a photomask and a lens onto a wafer.
The features are smaller than the wavelength of the light (193 nm here), so
what lands on the wafer is not a sharp copy of the mask. It is a blurred
intensity pattern called the aerial image, and it changes with the lens, the
shape of the light source and how far the wafer is from best focus.

Computational lithography is about predicting that image. A mask is only useful
if it prints correctly across the range of focus the process can hold, so the
same simulation is run for many candidate masks and for many focus values.
Tools like optical proximity correction and inverse lithography run it in a
loop, which is why its speed matters.

[`src/simulator.py`](../src/simulator.py) simulates an immersion scanner (NA
1.35) with a quadrupole source, using the Hopkins method. The light source is
partially coherent, so the image cannot be computed with a single FFT. Instead
the source and the lens are folded into one matrix, and that matrix is
decomposed into a few coherent systems which can each be computed with FFTs:

1. Build the transmission cross-coefficient (TCC) matrix. It describes how the
   source and the lens couple every pair of spatial frequencies of the mask.
   This is dense matrix multiplication, done by numpy's BLAS.
2. Find the leading 24 eigenvectors of the TCC, the coherent modes. This is a
   Hermitian eigensolve, done by scipy's LAPACK.
3. Filter the mask with each mode using scipy's 2-D FFTs and add up the
   intensities. The sum is the aerial image.

```
 source + lens + focus                        mask
          |                                     |
          v                                     v
   1. TCC matrix  -->  2. coherent modes  -->  3. FFT per mode  -->  aerial image
    (numpy BLAS)        (scipy LAPACK)          (scipy FFT)
```

Steps 1 and 2 depend only on the optics and not on the mask, so the modes are
cached. That gives two kinds of runs:

- A cold run is a new optical setting, for example a new focus value. All three
  steps run and most of the time goes to BLAS and LAPACK.
- A warm run is a new mask at a setting which was already computed. Only step 3
  runs and no BLAS is used.

A focus sweep is the cold run repeated: 16 focus values need 16 TCCs and 16
eigensolves. This is the case where the linear algebra library matters the
most.

The model has no resist or etch step and is not calibrated to a real process.
It is a real numpy and scipy workload, not a production simulator.

## 2. How wheel variants make this better

The simulator code is the same on every machine. How fast it runs depends on
what the numpy and scipy wheels were built against, and currently a wheel has
no way to say that.

For example, PyPI has two macOS arm64 wheels each for numpy and scipy. One
bundles OpenBLAS and the other uses Apple's Accelerate, and the only thing that
tells them apart is the macOS version in the platform tag:

| Wheel | Selected by | BLAS | Declared in metadata |
|---|---|---|---|
| `scipy-1.18.1-cp313-cp313-macosx_12_0_arm64` | macOS 12 or 13 | OpenBLAS | No |
| `scipy-1.18.1-cp313-cp313-macosx_14_0_arm64` | macOS 14 or later | Accelerate | No |
| `scipy-1.18.1-cp313-cp313-macosx_14_0_arm64-accelerate` | Variant property | Accelerate | `blas_lapack :: provider :: accelerate` |

This works on macOS only because the Accelerate build happens to need macOS 14.
There is no such trick on Linux, and no platform tag can say "needs AVX2" or
"uses MKL".

[Wheel variants](https://peps.python.org/pep-0825/) fix this by adding a label
and a set of properties to the wheel. The installer detects what the machine
supports and picks the best match. For this workload it means:

- The BLAS is declared. The variant wheel records it in `variant.json` and the
  benchmark prints it, so every result says which build it measured.
- The same mechanism works on every platform. The WheelNext index already has
  `openblas` and `x8664v4_mkl` builds for Linux.
- It covers CPU levels. A property like `x86_64 :: level :: v3` selects a build
  which no platform tag can describe.
- Nothing changes for the user. `uv run src/lithography.py` installs the best
  build for the machine, with the settings in [`uv.toml`](../uv.toml).

What is measured so far is narrower than that list. On this Mac the `accelerate`
variant is not faster than the default PyPI wheel, because both are Accelerate
builds. On an AVX2 Linux host the `openblas` variant matched PyPI as well (see
the [README](../README.md#benchmark)), because it bundles the same OpenBLAS.
The index has no `openblas` variant for macOS, so the benchmark below compares
Accelerate against PyPI's older OpenBLAS wheels. It shows how much the choice
of BLAS is worth, which is the choice variants make explicit. It does not show
a speed-up from the variant index itself.

## 3. Benchmarks

### Apple M4: Accelerate against OpenBLAS

Apple M4 (4 performance + 6 efficiency cores, 24 GB), macOS 27.3, uv 0.14.0,
CPython 3.13.18, numpy 2.5.4, scipy 1.18.1, 19 December 2026. Total time in
milliseconds. Each figure is the median of three interleaved processes, each
reporting the median of five runs, with one FFT worker.

| Case | Accelerate, variant | Accelerate, PyPI | OpenBLAS, default | OpenBLAS, 4 threads |
|---|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px, cold | 886 | 888 | 7812 | 1432 |
| One image, 1024 px, cold | 334 | 334 | 784 | 484 |
| One image, 1024 px, warm | 247 | 246 | 248 | 249 |
| One image, 2048 px, cold | 4517 | 4606 | 5836 | 5639 |

The same totals relative to the Accelerate variant:

| Case | Accelerate, PyPI | OpenBLAS, default | OpenBLAS, 4 threads |
|---|---:|---:|---:|
| Focus sweep, 16 × 512 px, cold | 1.0× | 8.8× | 1.6× |
| One image, 1024 px, cold | 1.0× | 2.3× | 1.4× |
| One image, 1024 px, warm | 1.0× | 1.0× | 1.0× |
| One image, 2048 px, cold | 1.0× | 1.3× | 1.2× |

Time per step, Accelerate variant against OpenBLAS with default threads:

| Case | TCC, Accelerate | TCC, OpenBLAS | Eigensolve, Accelerate | Eigensolve, OpenBLAS | FFT, Accelerate | FFT, OpenBLAS |
|---|---:|---:|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px | 78 | 2110 | 62 | 4362 | 382 | 662 |
| One image, 1024 px | 31 | 68 | 55 | 363 | 143 | 227 |
| One image, 2048 px | 370 | 734 | 3046 | 3662 | 662 | 745 |

Accelerate is faster in every case that uses BLAS or LAPACK. The gap is the
largest in the focus sweep, where many small problems run back to back: the
eigensolves take 70× longer on OpenBLAS with default threads. The warm case
uses no BLAS and is the same for all four.

OpenBLAS needs its thread count tuned, and no single setting is the best. Four
threads bring the focus sweep down from 7812 ms to 1432 ms, which is still
1.6× slower than Accelerate. One thread (a single run) gave 1055 ms for the
focus sweep but 11444 ms for the 2048 px image.

Why the defaults are so slow has not been isolated. numpy and scipy each bundle
their own OpenBLAS (0.3.34 and 0.3.31.dev) with its own thread pool, and the
thread limit removes most of the gap, which is consistent with the thread pool
contention measured on Linux in the README. FFT time also goes up in the cold
OpenBLAS runs even though the FFT does not call BLAS.

This is one machine on one day, on mains power. Accelerate's thread
settings were not varied.

### Linux x86-64: x86-64-v3 scipy wheels

Not measured yet. The index currently has no x86-64-v3 build, the only
CPU-specific variant is `x8664v4_mkl` which needs AVX-512.

The plan is to add x86-64-v3 scipy wheels and compare the PyPI wheel, the `openblas`
variant and the v3 variant on an AVX2 host, with the same four cases and thread
settings. This is where a variant could show a speed-up of its own.

### Reproducing

```sh
uv run --python 3.13 --reinstall src/lithography.py --benchmark              # Accelerate, variant
uv run --python 3.13 --no-config --reinstall src/lithography.py --benchmark  # Accelerate, PyPI

uv venv --no-config --python 3.13 .venv-openblas                             # OpenBLAS
MACOSX_DEPLOYMENT_TARGET=13.0 uv pip install --no-config \
  --python .venv-openblas/bin/python --python-platform aarch64-apple-darwin \
  numpy==2.5.4 scipy==1.18.1
.venv-openblas/bin/python src/lithography.py --benchmark
OPENBLAS_NUM_THREADS=4 .venv-openblas/bin/python src/lithography.py --benchmark
```

The OpenBLAS environment holds the `macosx_11_0_arm64` NumPy and
`macosx_12_0_arm64` SciPy wheels from PyPI.

## 4. Feedback on uv

Running this with wheel variants in uv turned up seven problems. The
error output and commands for each are in [uv-feedback.md](uv-feedback.md).
Findings 1 to 6 are with uv 0.14.0 on macOS arm64, and finding 7 is with uv
0.13.16 on Linux x86-64.

| | Finding | Effect here | Reported |
|---|---|---|---|
| 1 | A script environment is reused after the variant settings change | The benchmark compares the wrong wheels unless `--reinstall` is passed | No |
| 2 | The first run with the default interpreter fails | The index has no macOS arm64 wheel for CPython 3.15, so every command needs `--python 3.13` | No |
| 3 | The "not at the requested version" hint is wrong | Three different failures point at the same wrong cause | No |
| 4 | `uv lock --script` fails | The script cannot be locked | No |
| 5 | numpy's CPU provider is skipped, scipy's is not | The two packages may get different variants on a v4 host (not tested) | No |
| 6 | Nothing in the output or the help mentions variants | The script has to print the variant itself | No |
| 7 | The MKL variant is installed without `mkl` | `import numpy` fails | [#23931](https://github.com/astral-sh/uv/issues/23931) |

Finding 7 is reported as
[astral-sh/uv#23931](https://github.com/astral-sh/uv/issues/23931). The
`x8664v4_mkl` wheels don't bundle MKL, they declare it as a dependency which
only applies to the MKL variant, and uv does not install it. The others are not
reported yet. Findings 1 and 4 may be known gaps, the
[tracking issue](https://github.com/astral-sh/uv/issues/22043) says only the
pip interface is supported so far.

Finding 1 matters the most for benchmarking. Without `--reinstall` both columns
of a variant vs PyPI comparison measure the same wheels and uv prints nothing
about it, which is why the script prints the variant of each package.

It would help if uv:

- replaced the wheels when the variant selection changes, or said that the
  environment was reused (1);
- used or named another installed interpreter which has a compatible wheel (2);
- said that the version exists on the first index but has no compatible wheel
  there (3);
- said that variant wheels cannot be locked yet (4);
- showed the selected variant on install, like `+ numpy==2.5.4 (accelerate)`
  (6);
- evaluated variant markers against the selected wheel (7). This would also
  allow one shared OpenBLAS package for numpy and scipy, which would remove
  the second thread pool seen in the benchmarks.
