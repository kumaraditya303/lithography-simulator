# NumPy and SciPy wheels start two separate OpenBLAS thread pools

**Status:** observed on x86-64 Linux with uv 0.13.16, 18 December 2026, for
the ordinary PyPI wheels and for the `openblas` wheel variants. SciPy's reasons
were checked in the SciPy 1.18.1 source. Not yet reported upstream.

## Summary

NumPy 2.5.4 and SciPy 1.18.1 each bundle their own copy of OpenBLAS, and each
copy starts its own thread pool when the package is imported. On a 12-CPU
machine, importing both gives a process with 23 threads: the main thread and 11
OpenBLAS workers per library. When NumPy and SciPy do BLAS work at the same
time, the two pools can run up to 24 threads on 12 CPUs.

The `openblas` wheel variants on the WheelNext index behave the same way. One
shared OpenBLAS package would fix this, but not with SciPy 1.18. SciPy is built
for 32-bit integers, and its own build rules allow a 64-bit OpenBLAS only by
leaving out `scipy.odr` and changing the integer types of its public Cython
API.
`scipy.odr` is due for removal in SciPy 1.19. A shared package also needs uv to
install dependencies that depend on the selected variant, which it does not do
yet.

## What happens

[`thread-pools.sh`](../experiments/stage0/thread-pools.sh) installs both
packages into fresh environments and inspects them with
[threadpoolctl](https://github.com/joblib/threadpoolctl). The PyPI wheels and
the `openblas` variants give the same result:

| | NumPy | SciPy |
|---|---|---|
| Bundled library | `numpy.libs/libscipy_openblas64_-f48b354e.so` | `scipy.libs/libscipy_openblas-5f890258.so` |
| OpenBLAS version | 0.3.34.106.0 | 0.3.31.dev |
| Built against (from `show_config`) | `scipy_openblas64` | `scipy_openblas32`, `has ilp64: False` |
| Integer interface | ILP64 (calls `scipy_dgeev_64_`) | LP64 (calls `scipy_dgeev_`) |
| Threads, 12 CPUs | 12 (pthreads) | 12 (pthreads) |

| | Threads in the process |
|---|---:|
| Before importing NumPy and SciPy | 1 |
| After importing both | 23 |
| After importing both, `OPENBLAS_NUM_THREADS=2` | 3 |

The pools are started at import, before any BLAS call.

The PyPI and variant wheels use the same library file names, but the files
differ (different SHA-256), so on this host the variants differ from PyPI only
in how OpenBLAS was built.

## Why the libraries cannot be shared today

- **Each wheel bundles a private copy.** The extensions find their library in
  their own `numpy.libs/` or `scipy.libs/` directory. Neither package can see the
  other's copy.
- **They use different integer interfaces.** NumPy uses 64-bit integers (ILP64,
  symbols ending in `64_`) and SciPy uses 32-bit integers (LP64). An OpenBLAS
  build provides only one of the two: SciPy's build files say that only
  Accelerate and MKL are known to provide both in one library.
- **They use different OpenBLAS releases** (0.3.34 and 0.3.31).

## Why SciPy still uses 32-bit OpenBLAS

From the SciPy 1.18.1 source release:

1. **64-bit support is new, off by default and experimental.** The
   `use-ilp64` build option defaults to `false`, and `meson.options` says "NB
   ILP64 build is experimental". It was added in 1.17 and extended in 1.18, and
   the build docs still list ILP64 builds under "Work-in-progress".
2. **The public Cython API's integer types.** Compiled packages that use
   `scipy.linalg.cython_blas` and `cython_lapack` pass 32-bit `int`s. A fully
   64-bit build changes those types, so such packages would need changes; 1.18
   only just added tools to help them adapt. SciPy has a mode that keeps the
   Cython API 32-bit and uses 64-bit internally, but `scipy/meson.build` allows
   it only "when both LP64 and ILP64 symbols are present in the same shared
   library. As of now, only Accelerate and MKL are known to support this."
   `scipy-openblas64` has only the 64-bit symbols. So with OpenBLAS, the only
   64-bit option changes the types in SciPy's public Cython API.
3. **`scipy.odr`, the last Fortran module, builds only against 32-bit BLAS.**
   Its build links only the 32-bit library. The build docs say a 64-bit build
   currently needs either the 32-bit Cython API (ruled out for OpenBLAS by
   point 2) or a build without Fortran, which leaves out `scipy.odr`.
   `scipy.odr` was deprecated in 1.17 and is due for removal in 1.19. The docs
   say that after its removal "OpenBLAS and other libraries will also be
   supported".

So in 1.18, a 64-bit SciPy on OpenBLAS means both leaving out a public module
(`scipy.odr`) and changing the integer types of a public API. Sources:
`meson.options`, `scipy/meson.build` (the LP64/ILP64 comment, around line 238),
`scipy/odr/meson.build`, `doc/source/building/blas_lapack.rst`, and the 1.17.0
and 1.18.0 release notes, all in the
[scipy 1.18.1 sdist](https://pypi.org/project/scipy/1.18.1/#files). The
current docs are at
[Building: BLAS and LAPACK](https://scipy.github.io/devdocs/building/blas_lapack.html),
and the tracking issue for 64-bit support is
[scipy/scipy#21889](https://github.com/scipy/scipy/issues/21889).

## Why it matters

- **Oversubscription.** Each pool sizes itself to the whole machine. When both
  libraries are busy at once, for example when an application runs NumPy and
  SciPy work in separate threads, twice as many BLAS threads compete for the
  CPUs. OpenBLAS workers also keep spinning for a short time after each call
  before they sleep, so the two pools compete even between calls.
- **No single control.** `OPENBLAS_NUM_THREADS` and threadpoolctl's
  `threadpool_limits` happen to set both pools, because both libraries are
  OpenBLAS. But the two pools cannot coordinate, so the best a user can do is
  split the CPUs between them.
- **Idle threads.** 22 worker threads exist from import onwards, even in
  programs that use BLAS from only one of the two packages.

We have not measured a slowdown. In a quick test on a laptop under WSL2, NumPy
and SciPy multiplied 2500 × 2500 matrices at the same time from two Python
threads. Limiting each pool to 6 threads made this 6% faster with the PyPI
wheels and 14% faster with the variants, which is within the noise on that
machine. The cost is most likely in workloads that run many BLAS calls from
several application threads at once.

## The wheel variants today

| Variant | BLAS bundled? | Do NumPy and SciPy share one library? |
|---|---|---|
| `openblas` (Linux) | Yes | No: two libraries, two pools (shown above) |
| `x8664v4_mkl` (Linux) | No. Both declare `mkl; "blas_lapack::provider::mkl" in variant_properties` | One MKL package, but different interface libraries: NumPy links `libmkl_intel_ilp64`, `libmkl_intel_thread`, `libmkl_core` and `libiomp5`; SciPy links `libmkl_rt`. SciPy's build docs advise against mixing `mkl_rt` with the other MKL interface libraries. Not run here, because the host has no AVX-512 |
| `accelerate` (macOS) | No. Accelerate is part of macOS | Yes: both link the system framework. The thread pool was not inspected |

## Proposed fix: one OpenBLAS package for both

For the wheel producers (NumPy, SciPy and the WheelNext variant builds): make
the `openblas` variant depend on one shared OpenBLAS package, the way the MKL
variant depends on `mkl`.

1. **Choose one integer interface for both packages.** This is the hard part.
   NumPy is already ILP64, and going back to LP64 would cost it 64-bit
   indexing for large arrays. So SciPy would move to ILP64. SciPy's docs
   expect OpenBLAS to be supported once `scipy.odr` is removed, which is
   planned for 1.19. Two routes are left:
   - **An ILP64-only SciPy on `scipy-openblas64`.** This changes the integer
     types of `cython_blas` and `cython_lapack`, so downstream Cython users
     must adapt first. SciPy 1.18 added tools for that.
   - **An OpenBLAS build with both LP64 and ILP64 symbols in one library**, as
     MKL and Accelerate provide. SciPy could then keep its Cython API 32-bit
     and still share NumPy's library. No such OpenBLAS build is known; this is
     a question for the OpenBLAS and `scipy-openblas` maintainers.
2. **Depend on the library instead of bundling it.** OpenBLAS is already on
   PyPI as [`scipy-openblas64`](https://pypi.org/project/scipy-openblas64/) and
   [`scipy-openblas32`](https://pypi.org/project/scipy-openblas32/) (0.3.34.481.6
   when checked); these are the builds the wheels currently copy in. Both
   variants would declare, for example:

   ```text
   Requires-Dist: scipy-openblas64; "blas_lapack::provider::openblas" in variant_properties
   ```

   and load the library from the environment, as the MKL wheels load MKL.
3. **Agree on compatible versions**, so that the one installed copy suits both
   packages.

The environment then holds one OpenBLAS, with one thread pool that can be sized
once for the whole process.

This is only a proposal, and with SciPy 1.18 it cannot be done. Whether NumPy
and SciPy want an install-time dependency on a shared BLAS package, and
whether SciPy is ready to change its Cython API's integer types, are their
decisions. The same applies to the MKL variants: for one MKL runtime, both
packages should link the same MKL interface libraries. conda-forge and Linux
distributions already build both packages against one shared OpenBLAS, but we
have not tested those here.

## What it needs from uv

A shared-library variant only works if the installer cooperates. Two of our
uv findings ([uv-feedback.md](uv-feedback.md)) block it:

1. **Variant markers are not evaluated (finding 4).** uv parses
   `"blas_lapack::provider::..." in variant_properties` but treats it as false
   ([astral-sh/uv#23374](https://github.com/astral-sh/uv/pull/23374)), so a
   dependency gated on the variant is never installed. The MKL variant shows
   the result today: NumPy and SciPy are installed without `mkl`, and importing
   NumPy fails with `libmkl_intel_ilp64.so.3: cannot open shared object file`
   (see [mkl-not-installed.md](mkl-not-installed.md)). An `openblas` variant
   built the same way would fail the same way. "Evaluate variant markers
   against the selected wheel" is still open on the
   [wheel variants tracker](https://github.com/astral-sh/uv/issues/22043).
2. **The two packages must get the same variant (finding 3).** uv skips NumPy's
   x86-64 provider but not SciPy's, so on an x86-64-v4 machine automatic
   detection would likely give SciPy MKL and NumPy OpenBLAS. This is not yet
   confirmed on a v4 machine. Mixed variants mean two BLAS runtimes again, and
   possibly two OpenMP runtimes as well. A target file (`--variants-target`,
   uv 0.13.16) avoids the mismatch. We also suggest that uv warn when packages
   in one environment end up with different values for the same property, such
   as `blas_lapack::provider`.

## Workaround today

Split the CPUs between the two pools before NumPy and SciPy are imported:

```sh
OPENBLAS_NUM_THREADS=6 python app.py   # 12 CPUs: at most 6 + 6 BLAS threads
```

or with `threadpoolctl.threadpool_limits(6)` around the work. This caps the
oversubscription but leaves two pools and their idle threads.

## Not verified

- Whether OpenBLAS could be built with both LP64 and ILP64 symbols in one
  library. SciPy's build files only say that no such build is known.
- What SciPy 1.19 will actually support once `scipy.odr` is removed.
- How the MKL variant behaves with NumPy on `libmkl_intel_ilp64` and SciPy on
  `libmkl_rt` in one process, and how many thread pools it runs. This needs an
  x86-64-v4 host.
- How Accelerate manages threads.
- A measured slowdown from two pools.

## Repro

You need x86-64 Linux and uv 0.13.16 or later. The script uses a temporary
directory and cache:

```sh
experiments/stage0/thread-pools.sh        # optional argument: Python version
```

Transcript: [`uv-0.13.16-thread-pools-linux-x86_64.txt`](../experiments/stage0/results/uv-0.13.16-thread-pools-linux-x86_64.txt).
