# Wheel variant inventory

Checked on 16 December 2026 with uv 0.13.15 (Homebrew, macOS arm64).
Scope: NumPy 2.5.4 and SciPy 1.18.1.

## Indexes

| Index | NumPy / SciPy pages | Result with uv 0.13.15 |
|---|---|---|
| `https://pypi.org/simple` | Ordinary wheels only | Works |
| `https://pypi.anaconda.org/mgorny/simple/` | HTML, with `*-variants.json` links | Works with `wheel-variants` |
| `https://wheelnext.github.io/variants-index/v0.2.0/` | HTML; same JSON files (identical hashes), wheels linked from the channel above | Works with `wheel-variants` |
| `https://wheelnext.github.io/variants-index/` | Landing page; `numpy/` and `scipy/` return 404 | Not a Simple API root |

The generator was read at `wheelnext/variants-index` commit
`38c7e055c8793cd066aec5500c75a63ecb5ddb0b`. No local index was needed. It omits
PyPI's wheels for any version the channel also has, so for these two versions
the hosted index has no ordinary wheels to fall back on.

## Metadata schemas

| Source | `$schema` |
|---|---|
| uv 0.13.15 recognizes | `.../peps/825/v0.1.1.json`, `.../peps/850/v0.2.0.json` |
| `variants.json` for both releases | `https://variants-schema.wheelnext.dev/v0.2.0.json` |
| `variant.json` inside every wheel inspected | `https://variants-schema.wheelnext.dev/v0.0.3.json` |

uv logs the last two as unknown schemas, but uses them because their structure
still parses. Nothing here was edited to make that happen.

The BLAS property is **`blas_lapack :: provider :: <name>`**, not
`blas_lapack :: library :: <name>` as in the plan and in uv's own tests. The
static order is `accelerate`, `openblas`, `mkl`. The namespace order is
`x86_64`, `aarch64`, `blas_lapack`.

## CPython 3.14 variant wheels

All are from `https://pypi.anaconda.org/mgorny/simple/{package}/{version}/`.

| Wheel | Properties | Build configuration | Bytes | SHA-256 |
|---|---|---|---:|---|
| numpy `linux_x86_64-openblas` | provider openblas | OpenBLAS 0.3.34.106.0, GCC 11.4 | 16543769 | `1867cb0635038a9babf3462829bfa10475be8dcbbd5ec2587d3ada3dc1a570f5` |
| numpy `linux_x86_64-x8664v4_mkl` | provider mkl, x86_64 level v4 | MKL 2026.2 (ILP64), GCC 11.4 | 7718080 | `9ef71428c7cad91a06a9ca25575633e5cb93515b1b1c08a571b13357e0acbedd` |
| numpy `linux_aarch64-openblas` | provider openblas | OpenBLAS 0.3.34.106.0, GCC 11.4 | 15489626 | `354a5d87353952e47504884b70b398828386bd2ad4ef19326da82c15344d20c0` |
| numpy `macosx_14_0_arm64-accelerate` | provider accelerate | Accelerate, Clang 15 | 5441637 | `ef9bd8f6e9ea68a66416631012d0d22535acaf36a25ae4ee4fb2a7772f531ce9` |
| numpy `macosx_14_0_arm64-openblas` | provider openblas | OpenBLAS 0.3.34.106.0, Clang 15 | 12005627 | `613608cacbf928afc912484591c74511bba27e4cc4236c3523988a17ed7681dd` |
| numpy `macosx_15_0_x86_64-accelerate` | provider accelerate | Accelerate, Clang 17 | 6777943 | `ee58155679f80f441977c7741711aedbcfc98cfdc93e5c6285ab072a0297b20c` |
| numpy `macosx_15_0_x86_64-openblas` | provider openblas | OpenBLAS 0.3.34.106.0, Clang 17 | 16991478 | `3d510109061a34927f58f40b071bb4f21b94878939c3be4851ce841f9b54f89b` |
| scipy `linux_x86_64-openblas` | provider openblas | OpenBLAS 0.3.31.dev, GCC 11.4 | 34824205 | `c2ad0c03dd290db13ae700f2c85b28e768a7d2967095867aac02f3aa2549bc05` † |
| scipy `linux_x86_64-x8664v4_mkl` | provider mkl, x86_64 level v4 | MKL 2026.1, GCC 11.4 | 26651004 | `72f8daee611c8424c2c570618b58261d46935711a8af805644a7c65879cd12a4` |
| scipy `linux_aarch64-openblas` | provider openblas | OpenBLAS 0.3.31.dev, GCC 11.4 | 33302047 | `09f66a18890ddf0bf8716015bcee9016e34d3cc5112815303965a6ea1b22f7f6` † |
| scipy `macosx_14_0_arm64-accelerate` | provider accelerate | Accelerate, Clang 15 | 20437809 | `c8bc128571452f0471faa905fd4c719f4ca80e51bcea2b457dec316a9938a7a4` |
| scipy `macosx_15_0_x86_64-accelerate` | provider accelerate | Accelerate, Clang 17 | 22955897 | `138808275fd5cc8841d6ca10ba8786a7a9829f6747fd92f2e20ba19b92bd580d` † |

† Hash as reported by the Anaconda API. The other hashes were also checked
against a full download.

- Metadata and `__config__.py` were read from the wheels without importing them.
  The compiler arguments recorded there are empty for every wheel, including the
  v4 ones, so the recorded configuration does not show the CPU target.
- The Linux filenames say `linux_*`, while the `WHEEL` files inside say
  `manylinux_2_35_*`.
- Every wheel declares `mkl; "blas_lapack::provider::mkl" in variant_properties`.
- The Linux NumPy and SciPy wheels are built against different BLAS releases.

### Other Python versions

Wheels for CPython 3.12 and 3.13 cover the same platforms as 3.14. CPython 3.15
does too for NumPy, but SciPy lacks `macosx_14_0_arm64-accelerate` and
`linux_aarch64-openblas`.

### Missing

- x86-64-v3 for either package. The only CPU-specific builds are v4 with MKL.
- MKL without v4, or v4 with OpenBLAS, so BLAS and CPU level cannot be separated.
- SciPy with OpenBLAS on macOS.
- Null variants, free-threaded (`cp314t`) wheels, and AArch64 CPU levels.

PyPI has ordinary wheels of both versions for 3.14 and 3.14t on all of these
platforms. On macOS 14 or later it already serves Accelerate builds.

## FFT code generation

SciPy 1.18.1's FFT is DUCC (`scipy/fft/_duccfft`). Registers used in the
disassembled Linux x86-64 extension, counted by operand:

| Wheel | xmm | ymm | zmm | FMA instructions |
|---|---:|---:|---:|---:|
| PyPI manylinux | 121729 | 0 | 0 | 0 |
| Channel, OpenBLAS | 90955 | 0 | 0 | 0 |
| Channel, v4 + MKL | 90263 | 35924 | 10577 | 9780 |

Both baselines are SSE-only, and have no AVX code that runtime dispatch could
reach. A v3 SciPy build should therefore change the FFT code. This is static
evidence only: it shows what code is present, not what runs or how fast.

Raw output: [`scipy-fft-simd.txt`](../experiments/stage0/results/scipy-fft-simd.txt).

## Installation results

On an Apple M4 with macOS 27.2.1 and CPython 3.14.10:

| Case | Selected | Works |
|---|---|---|
| `uv pip install`, PyPI | ordinary `macosx_14_0_arm64` wheels | Yes |
| `uv pip install`, either variant index | `accelerate` for both | Yes |
| Hosted index, preview off | none: "only unsupported wheel variants" | Fails as expected |
| Direct URL to NumPy `openblas`, SciPy from PyPI | as requested | Yes |
| `uv run`, inline variant settings | `accelerate` for both | Yes |
| `uv lock`, script or project | none | No |
| Free-threaded 3.14t | none: no `cp314t` wheels | No |
| Dry run for Linux x86-64 and AArch64 | `openblas` for both | Resolution only |
| Dry run for macOS 15 x86-64 | `accelerate` for both | Resolution only |

No Linux wheel and no v4 or MKL wheel was run: this host cannot execute them.
Transcript: [`uv-0.13.15-macos-arm64.txt`](../experiments/stage0/results/uv-0.13.15-macos-arm64.txt).

On an x86-64-v3 Linux host (Ryzen 5 7535HS, Ubuntu 26.04.1 under WSL2, CPython
3.12.3, 3.13.18, 3.14.7, 3.15.0rc1 and 3.14.7t):

| Case | Selected | Works |
|---|---|---|
| `uv pip install`, PyPI | ordinary `manylinux_2_27_x86_64.manylinux_2_28_x86_64` wheels | Yes, all five Pythons |
| `uv pip install`, either variant index | `openblas` for both; v4 + MKL passed over | Yes, 3.12 to 3.14 |
| Hosted index, preview off | none: "only unsupported wheel variants" | Fails as expected |
| `uv run`, inline variant settings | `openblas` for both | Yes |
| `uv lock --script` | none, with a self-contradicting message | No |
| `--variants-target`, v4 + MKL (uv 0.13.16) | `x8664v4_mkl` for both; `mkl` not installed | Installs; import fails |
| `--variants-target`, v3 + OpenBLAS (uv 0.13.16) | `openblas` for both | Yes |

The `openblas` wheels bundle the same OpenBLAS releases as PyPI's wheels, under
the same file names, but the files differ.
Transcripts: [`uv-0.13.15-linux-x86_64.txt`](../experiments/stage0/results/uv-0.13.15-linux-x86_64.txt),
[`uv-0.13.16-variants-target-linux-x86_64.txt`](../experiments/stage0/results/uv-0.13.16-variants-target-linux-x86_64.txt).
