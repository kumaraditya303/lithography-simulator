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

What is measured so far is narrower than that list. The index's `accelerate`
and `openblas` variants use the same BLAS as PyPI's wheels and are no faster.
Two variants built here, one in which numpy and scipy share one OpenBLAS and
one in which they share one MKL, are faster. All of them are in the tables
below.

## 3. Benchmark: one shared OpenBLAS

PyPI's numpy and scipy wheels for Linux each bundle their own OpenBLAS, and
each starts its own thread pool.

Each pool starts one worker thread per CPU, so on a 64-thread host the two
pools have about twice as many threads as there are CPUs. This is
oversubscription. The TCC runs on numpy's pool and the eigensolve on scipy's.
With one shared OpenBLAS there is one pool, and the process has 127 threads
instead of 190.

The thread counts break down as follows. An OpenBLAS pool on the 64-thread
host has 63 workers, and the thread which makes the call is the 64th. scipy.fft
has its own pool of 63 threads, which it starts on its first FFT even with
`workers=1`. On a 10-CPU Mac, the first `scipy.fft.fft2` call with `workers=1`
started 9 threads.

| | Main thread | numpy's OpenBLAS | scipy's OpenBLAS | scipy.fft | Total |
|---|---:|---:|---:|---:|---:|
| PyPI wheels | 1 | 63 | 63 | 63 | 190 |
| Shared OpenBLAS | 1 | 63, shared with scipy | | 63 | 127 |

The index has no x86-64-v3 build, so the wheels were built here, from patched
copies of the WheelNext forks (numpy `2.5.4-variants` at `4a086c132`, scipy
`wheel-variants` at `a59cf7645`) in an Ubuntu 22.04 container for CPython 3.13.
The wheels are not published, but they can be
[built locally](#building-the-wheels-locally). How they were built is described
[below](#how-the-wheels-were-built):

| | PyPI wheels | `x8664v3_openblas64` wheels |
|---|---|---|
| numpy's BLAS | bundled OpenBLAS 0.3.34, ILP64 | `scipy-openblas64` 0.3.34.106.0, ILP64 |
| scipy's BLAS | bundled OpenBLAS 0.3.31, LP64 | the same `scipy-openblas64`, ILP64 |
| OpenBLAS thread pools | 2 | 1 |
| Threads in the benchmark process | 190 | 127 |
| Compiler baseline | x86-64 | x86-64-v3 |

The wheels declare `scipy-openblas64` as a dependency of the `openblas64`
variant and contain no OpenBLAS. A `_distributor_init_local.py` in each package
imports `scipy_openblas64`, which loads the library, and the extension modules
also have a run path to it.

The variant wheels are also built for x86-64-v3, a CPU level which includes
AVX2 and FMA. PyPI's wheels have to run on older x86-64 CPUs too, so numpy and
scipy are compiled for a lower baseline without AVX2 (numpy picks AVX2 versions
of some of its functions at run time). A v3 build lets the compiler use AVX2 in
all of their compiled code, and the installer only picks it on a CPU which has
AVX2. OpenBLAS already picks AVX2 kernels at run time in both builds, so this
does not change the TCC or the eigensolve. It does make the FFTs faster:
`scipy.fft` is C++ code compiled as part of scipy, and the v3 build uses AVX2
for it.

AMD Ryzen Threadripper 3970X, Linux 6.8, CPython 3.13.18, 21 December 2026,
default thread settings, one FFT worker. Total time in milliseconds, median of
two runs (`--repeat 2`). The index's `openblas` variant is included for
comparison:

| Case | PyPI | Index `openblas` variant | Shared OpenBLAS variant | Shared against PyPI |
|---|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px, cold | 3418 | 3242 | 1891 | 1.8× |
| One image, 1024 px, cold | 876 | 877 | 627 | 1.4× |
| One image, 1024 px, warm | 447 | 467 | 383 | 1.2× |

Time per step in the two cold cases, in milliseconds:

| Case | Step | PyPI | Index `openblas` variant | Shared OpenBLAS variant |
|---|---|---:|---:|---:|
| Focus sweep, 16 × 512 px | TCC | 276 | 211 | 251 |
| | Eigensolve | 1173 | 1204 | 132 |
| | FFT | 1021 | 1040 | 708 |
| One image, 1024 px, cold | TCC | 162 | 133 | 117 |
| | Eigensolve | 224 | 244 | 93 |
| | FFT | 262 | 264 | 177 |

With one thread pool the eigensolves of the focus sweep take 132 ms instead of
1173 ms, and the sweep is 1.8× faster. The cold 1024 px image is 1.4× faster.
The index's `openblas` variant is within 5% of PyPI in every case, in both
directions.

FFT time is also lower with the shared OpenBLAS wheels, which is the whole of
the 1.2× in the warm case (170 ms against 245 ms). The FFT does not call BLAS.
It is faster because the x86-64-v3 build uses AVX2 for it, as above.

A run on 19 December 2026 gave 3323 ms against 1905 ms for the focus sweep
(1.7×) and 1012 ms against 663 ms for the cold 1024 px image (1.5×).

Limits of this measurement:

- Each column is one process with two runs per case, run one after the other.
- scipy's OpenBLAS changes from 0.3.31 to 0.3.34 and from LP64 to ILP64 at the
  same time, so the result is not only the thread pool.
- The repository tests and `--self-test` pass on the new wheels. scipy's ILP64
  build is marked experimental upstream.

### One shared MKL

The `x8664v3_mkl` wheels are built by the same steps against MKL 2026.3.0.
numpy and scipy both link `libmkl_rt` from the `mkl` wheel, so there is one
BLAS thread pool. The process has 95 threads, against 127 with the shared
OpenBLAS and 190 with PyPI's wheels.

These times are from a later run on the same host, with PyPI and the shared
OpenBLAS wheels run again, so they should not be compared with the tables
above. Each is the mean of two processes with `--repeat 2`, in milliseconds:

![Total time of three benchmark cases with PyPI wheels, the shared OpenBLAS variant and the shared MKL variant](images/benchmark.png)

| Case | PyPI | Shared OpenBLAS variant | Shared MKL variant | MKL against PyPI |
|---|---:|---:|---:|---:|
| Focus sweep, 16 × 512 px, cold | 3321 | 1841 | 1790 | 1.9× |
| One image, 1024 px, cold | 878 | 684 | 595 | 1.5× |
| One image, 1024 px, warm | 481 | 403 | 385 | 1.2× |

| Case | Step | PyPI | Shared OpenBLAS variant | Shared MKL variant |
|---|---|---:|---:|---:|
| Focus sweep, 16 × 512 px | TCC | 263 | 237 | 249 |
| | Eigensolve | 1237 | 115 | 97 |
| | FFT | 953 | 676 | 562 |
| One image, 1024 px, cold | TCC | 147 | 129 | 98 |
| | Eigensolve | 220 | 119 | 79 |
| | FFT | 269 | 182 | 174 |

### How the wheels were built

- **Sources.** The WheelNext forks of numpy (branch `2.5.4-variants` at
  `4a086c132`) and scipy (branch `wheel-variants` at `a59cf7645`), with the two
  patches below. The versions were set to `2.5.4.post1` and `1.18.1.post1`.
- **Environment.** An Ubuntu 22.04 container with gcc 11, CPython 3.13.
- **BLAS.** Both packages are built against `scipy-openblas64` 0.3.34.106.0,
  the 64-bit integer (ILP64) OpenBLAS which numpy also uses on PyPI. scipy is
  built ILP64 too, instead of its usual 32-bit OpenBLAS.
- **CPU level.** Both packages are compiled for x86-64-v3 (AVX2 and FMA). In
  numpy the baseline is named `X86_V3`.
- **No bundled OpenBLAS.** The wheels contain no copy of OpenBLAS. A
  `_distributor_init_local.py` in each package imports `scipy_openblas64`,
  which loads the library, and the extension modules have a run path to it.
  So numpy and scipy load the same library file.
- **Variant metadata.** The variant label is `x8664v3_openblas64`, with the
  properties `x86_64 :: level :: v3` and
  `blas_lapack :: provider :: openblas64`. The wheels declare
  `scipy-openblas64; "blas_lapack::provider::openblas64" in variant_properties`
  as a dependency, so it only applies to this variant.
- **Index.** The wheels were served from a local directory used as a variant
  index: one `index.html` and one `<name>-<version>-variants.json` per package,
  named by an `[[index]]` with a relative `url` in a `uv.toml`.

Two patches to the forks were needed:

1. numpy's x86-64-v3 baseline was named `AVX2`, which numpy 2.5 rejects. It is
   `X86_V3` now.
2. numpy's `pyproject.toml` named the entry points of the `x86_64` and
   `aarch64` providers (`plugin-api`), which made uv reject every numpy variant
   which needs the CPU level (finding 5 below). Removing the two `plugin-api`
   lines was enough.

Both are in [`variants/patches/`](../variants/patches), together with the
changes for the shared OpenBLAS and the new variant label.

### Building the wheels locally

[`variants/`](../variants) has what is needed to build the wheels on Linux
x86-64. It needs conda, uv, git and unzip, and no root access:

```sh
variants/build.sh          # numpy and scipy
variants/build.sh scipy    # one package
```

[`build.sh`](../variants/build.sh) does the following, and writes everything
to `variants/work/`, which git ignores:

1. Creates a conda environment with gcc, g++ and gfortran 11 from
   [`environment.yml`](../variants/environment.yml). CPython 3.13 comes from
   uv, and the Python build tools from pip.
2. Clones the two forks at the commits above and applies
   `variants/patches/<package>.patch`.
3. Runs the fork's own `build-variants.sh` for the `x8664v3_openblas64`
   variant, which builds the wheel and runs `auditwheel` on it.
4. Sets the run path of each extension module which uses OpenBLAS to the
   relative path of `scipy_openblas64/lib`.
5. Copies the wheels to `variants/work/openblas64/wheels` and makes a local
   variant index of them in `variants/work/openblas64/index`.

The first run also downloads the compilers and the sources. `variants/work/`
takes about 2 GB.

The wheels in the table above were built by the same steps in an Ubuntu 22.04
container, before the script used conda. The compiler release is the same
(gcc 11), but conda's compilers target a newer glibc, so wheels built this way
need glibc 2.38 or later.

`BLAS=mkl variants/build.sh` builds an `x8664v3_mkl` variant by the same
steps, in which numpy and scipy share one MKL from the `mkl` wheel. It is
installed with `variants/mkl.toml` and `mkl==2026.3.0` in place of
`scipy-openblas64`.

### Reproducing the result

The result needs the `x8664v3_openblas64` wheels, which are not published, so
they have to be built first, as above. The WheelNext index has `openblas`
variants of numpy and scipy, but they bundle two OpenBLAS copies like PyPI's
wheels, and the table above shows they are no faster.

```sh
uv venv --no-config --python 3.13
uv pip install --config-file variants/openblas64.toml numpy scipy scipy-openblas64
.venv/bin/python src/lithography.py --benchmark
```

[`variants/openblas64.toml`](../variants/openblas64.toml) names the local
index and turns on uv's wheel variant support. Two workarounds were needed:

- numpy's variant metadata had to be changed before uv accepted the v3 build
  (finding 5 below).
- `scipy-openblas64` has to be named in the install command, because uv does
  not install a dependency which only applies to the selected variant
  (finding 7 below, [astral-sh/uv#23931](https://github.com/astral-sh/uv/issues/23931)).

No flag was needed to select the variant. The local index only had the
`x8664v3_openblas64` builds, so they were the only candidates, and uv only had
to check that the CPU supports x86-64-v3. With several BLAS variants of the
same version on one index, uv picks by the priority order in the package's
`variants.json`, and `--variants-target` can override it.

## 4. Feedback on uv

Running this with wheel variants in uv turned up eight problems. The
error output and commands for each are in [uv-feedback.md](uv-feedback.md).
Findings 1 to 6 are with uv 0.14.0 on macOS arm64, and finding 7 is with uv
0.13.16 on Linux x86-64. Findings 5, 7 and 8 were seen again with uv 0.14.0 on
Linux x86-64 while installing the wheels built here.

| | Finding | Effect here | Reported |
|---|---|---|---|
| 1 | A script environment is reused after the variant settings change | The benchmark compares the wrong wheels unless `--reinstall` is passed | No |
| 2 | The first run with the default interpreter fails | The index has no macOS arm64 wheel for CPython 3.15, so every command needs `--python 3.13` | No |
| 3 | The "not at the requested version" hint is wrong | Four different failures point at the same wrong cause | No |
| 4 | `uv lock --script` fails | The script cannot be locked | No |
| 5 | numpy's CPU provider is skipped, scipy's is not | numpy's x86-64-v3 variant could not be installed until its metadata was changed | No |
| 6 | Nothing in the output or the help mentions variants | The script has to print the variant itself | No |
| 7 | A variant is installed without its own dependency (`mkl`, `scipy-openblas64`) | `import numpy` fails | [#23931](https://github.com/astral-sh/uv/issues/23931) |
| 8 | A rejected variant is not named | "only unsupported wheel variants" does not say which property failed | No |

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
- said which variant property was unsupported when it rejects a wheel (8);
- evaluated variant markers against the selected wheel (7). The shared
  OpenBLAS and MKL wheels built here need this: until then `scipy-openblas64`
  or `mkl` has to be installed by name.
