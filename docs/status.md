# Status

16 December 2026. Stages 0 and 1 of [the plan](../lithography.md) are complete
and waiting for review. Nothing from later stages has been started. Linux x86-64
has since been tested on an x86-64-v3 host; see [Linux x86-64](#linux-x86-64).

## Implemented and tested

Host: Apple M4, 24 GB, macOS 27.2.1, uv 0.13.15.

- 57 tests pass with ordinary wheels on CPython 3.12, 3.13, 3.14, 3.15 and 3.14t,
  and on 3.14 with the Accelerate variants and with the OpenBLAS NumPy variant.
  They include direct comparison with upstream at 256 and 1024 pixels.
- `uv run lithography.py` works with ordinary wheels, and
  `uv run experiments/lithography_variants.py` with variants.
- The 1024-pixel image is identical with the ordinary and variant Accelerate
  builds. With OpenBLAS the largest difference is 5e-16.
- With nominal settings the 24-mode cut does not split a degenerate eigenvalue
  pair at any size and focus checked (64 to 1024 pixels). The script warns if
  other settings do.

## Workload profile

Default line-space mask, one BLAS thread requested, one FFT worker. At 1024
pixels, the median of five fresh processes, in milliseconds:

| NumPy build | TCC contraction | Eigensolve | FFT | Other propagation | Total, cold | Total, warm |
|---|---:|---:|---:|---:|---:|---:|
| PyPI, Accelerate | 24 | 231 | 142 | 105 | 518 | 245 |
| Variant, OpenBLAS | 135 | 300 | 141 | 105 | 699 | 245 |

SciPy was the same PyPI wheel in both rows, so this compares NumPy's BLAS only.
The two builds were run alternately, and totals varied by about 1%. Thread limits
were set through `VECLIB_MAXIMUM_THREADS` and `OPENBLAS_NUM_THREADS`, and were
not verified, so treat this as a profile rather than a controlled benchmark.

- Both BLAS/LAPACK and FFT take significant time at 1024 pixels.
- In warm runs 57% of the time is FFT. The rest is NumPy array arithmetic, which
  limits what a faster FFT can gain overall.
- At 2048 pixels the eigensolve dominates: 17 of 19 seconds (one run).

## Linux x86-64

Host: AMD Ryzen 5 7535HS (Zen 3+, AVX2 and FMA, no AVX-512, so x86-64-v3),
12 logical CPUs, 7 GB, Ubuntu 26.04.1 under WSL2 (kernel 6.18), glibc 2.43,
uv 0.13.15 from PyPI.

- All 57 tests pass, including the three live comparisons with the upstream
  file (SHA-256 checked against [provenance](provenance.md)). Ordinary wheels:
  CPython 3.12.3, 3.13.18, 3.14.7, 3.15.0rc1 and 3.14.7t. Variant wheels:
  3.12, 3.13 and 3.14.
- uv selected the `openblas` variant of both packages on every Python, and
  passed over SciPy's v4 + MKL wheel, as it should on this CPU. uv does not log
  the CPU level it detected.
- [`reproduce.sh`](../experiments/stage0/reproduce.sh) gives the same results
  as on macOS: findings 1, 2 and 3 in [uv-feedback.md](uv-feedback.md)
  reproduce. The `uv lock` error message is different and contradicts itself;
  see finding 2. Transcript:
  [`uv-0.13.15-linux-x86_64.txt`](../experiments/stage0/results/uv-0.13.15-linux-x86_64.txt).
- PyPI and the variant channel bundle the same OpenBLAS releases (NumPy
  0.3.34.106.0, SciPy 0.3.31.dev, Haswell kernels), but the library files are
  different builds. So on Linux x86-64 the only variant uv can pick for this
  host differs from PyPI only in how it was built.
- The 1024-pixel image is identical with the ordinary and variant builds.
- uv 0.13.16 (released today) gives the same `reproduce.sh` output as 0.13.15.
  Its new `--variants-target` was tried with
  [`variants-target.sh`](../experiments/stage0/variants-target.sh), using a
  target file in place of CPU detection:
  - It selects the BLAS and CPU level as asked, with `uv pip` and `uv run`.
  - With a v4 + MKL target, both packages get v4 + MKL, so finding 3's mismatch
    does not happen on this path.
  - Finding 4 is confirmed: the v4 + MKL wheels install without MKL, and
    importing NumPy fails with `libmkl_intel_ilp64.so.3: cannot open shared
    object file`.
  - Changing the target reuses the old environment (finding 1).

Profile at 1024 pixels, using the macOS protocol. Thread counts were checked
with threadpoolctl: one OpenBLAS thread in each library. Median of five fresh
processes, run alternately, in milliseconds:

| NumPy and SciPy | TCC contraction | Eigensolve | FFT | Other propagation | Total, cold | Total, warm |
|---|---:|---:|---:|---:|---:|---:|
| PyPI | 158 | 390 | 272 | 351 | 1302 | 636 |
| Variant, OpenBLAS | 141 | 358 | 272 | 279 | 1113 | 604 |

This is a laptop under WSL2, and cold totals ranged from 1141 to 1925 ms (PyPI)
and from 1096 to 1360 ms (variant). Most of the difference is in NumPy array
arithmetic, not BLAS. Treat the two builds as equal until the profile is run on
a quiet machine. FFT time is the same, as the SSE-only DUCC code in both wheels
would suggest.

## Choices that differ from the plan

- The default pitch and width are 128 and 64 nm, not 160 and 80, so that a whole
  number of periods fits the 256, 512 and 1024 nm fields.
- `scipy.linalg.eigh` was not added as an option. SciPy is used only for FFTs, so
  SciPy's own BLAS variant does not affect this workload.
- `--max-memory-gib` was added as the memory guard.

## Not tested

- AArch64 Linux wheels were only resolved and inspected.
- Running the v4 + MKL wheels. They have been installed with a target file, but
  without MKL they cannot be imported, and this host has no AVX-512.
- Automatic CPU detection on a v4 host, and so whether finding 3 in
  [uv-feedback.md](uv-feedback.md) gives NumPy and SciPy different BLAS
  libraries there. On a v3 host the NumPy skip changes nothing, because no v3
  wheel exists.
- Windows, and any GPU.

## Next

The v3 host above has done everything that does not need AVX-512, and has
answered the MKL question: MKL is not installed. What remains needs an
x86-64-v4 Linux machine and no new wheels: run `reproduce.sh` there, to see
whether automatic detection gives NumPy and SciPy different BLAS libraries. To
run the tests with the v4 + MKL wheels, install `mkl` by hand.

A [draft comment](uv-issue-22043-comment.md) for the uv tracking issue
[#22043](https://github.com/astral-sh/uv/issues/22043) is ready, but not posted.

After that, the one missing artifact worth asking for is a SciPy 1.18.1
x86-64-v3 + OpenBLAS wheel from the recipe of the existing OpenBLAS one.

Decisions for review:

1. Is an x86-64-v4 Linux host available?
2. Should the findings be reported upstream, starting with the comment on
   #22043, and who should raise the NumPy metadata mismatch?
3. Should SciPy's LAPACK become part of the workload, so that its BLAS variant
   matters?
