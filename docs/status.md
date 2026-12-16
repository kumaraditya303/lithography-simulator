# Status

16 December 2026. Stages 0 and 1 of [the plan](../lithography.md) are complete
and waiting for review. Nothing from later stages has been started.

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

## Choices that differ from the plan

- The default pitch and width are 128 and 64 nm, not 160 and 80, so that a whole
  number of periods fits the 256, 512 and 1024 nm fields.
- `scipy.linalg.eigh` was not added as an option. SciPy is used only for FFTs, so
  SciPy's own BLAS variant does not affect this workload.
- `--max-memory-gib` was added as the memory guard.

## Not tested

- Linux, x86-64 and AArch64 Linux wheels were only resolved and inspected.
- CPU detection, v4 and MKL wheels, including findings 3 and 4 in
  [uv-feedback.md](uv-feedback.md).
- Windows, and any GPU.

## Next

The smallest useful experiment needs an x86-64-v4 Linux machine and no new
wheels: run `reproduce.sh` and the tests there. It would show whether uv gives
NumPy and SciPy different BLAS libraries, and whether MKL is installed.

After that, the one missing artifact worth asking for is a SciPy 1.18.1
x86-64-v3 + OpenBLAS wheel from the recipe of the existing OpenBLAS one.

Decisions for review:

1. Is an x86-64-v4 Linux host available?
2. Should findings 1 to 3 be reported upstream, and who should raise the NumPy
   metadata mismatch?
3. Should SciPy's LAPACK become part of the workload, so that its BLAS variant
   matters?
