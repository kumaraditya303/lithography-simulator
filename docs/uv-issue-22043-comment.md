We've been trying wheel variants with a small but real NumPy + SciPy workload: a computational lithography simulator (aerial-image model). It builds a TCC matrix with BLAS, runs `np.linalg.eigh`, then does a few dozen 2-D FFTs per image with `scipy.fft`. We used the NumPy 2.5.4 / SciPy 1.18.1 variant wheels from `https://wheelnext.github.io/variants-index/v0.2.0/`, tested on macOS arm64 (uv 0.13.15) and on an x86-64-v3 Linux machine (Zen 3+, no AVX-512; uv 0.13.15 and 0.13.16). The `pip` path works well. On both platforms uv picks Accelerate or OpenBLAS as expected, and the simulator's tests pass with the variant wheels on CPython 3.12 to 3.14. Some feedback that may be useful for the open items:

### 1. v4 + MKL wheels install without MKL (for "Evaluate variant markers against the selected wheel")

Both packages declare `Requires-Dist: mkl; "blas_lapack::provider::mkl" in variant_properties`. As expected from #23374, that marker is currently false, so selecting the MKL variant gives a broken environment. Repro with a target file on 0.13.16:

```toml
# v4.toml
[x86_64]
level = ["v4", "v3", "v2", "v1"]

[blas_lapack]
provider = ["mkl", "openblas"]
```

```console
$ UV_VARIANTS_TARGET=v4.toml uv run --python 3.14 --preview-features wheel-variants \
    --index https://wheelnext.github.io/variants-index/v0.2.0/ probe.py   # deps: numpy==2.5.4, scipy==1.18.1
...
Original error was: libmkl_intel_ilp64.so.3: cannot open shared object file: No such file or directory
```

Only `numpy` and `scipy` are installed. The extensions link `libmkl_intel_ilp64.so.3`, `libmkl_core.so.3`, `libiomp5.so` (NumPy) and `libmkl_rt.so.3` (SciPy), and none of them are bundled. Until variant markers are evaluated, should selection avoid variants whose dependencies are gated on their own properties, or at least warn? Today this fails at import time rather than at install time. Adding `mkl==2026.*` from PyPI as an explicit requirement works around it: the wheels' `RUNPATH` (`$ORIGIN/../../../..`) finds the libraries in the environment's `lib/`. However, it installs about 1 GB of MKL on hosts that get OpenBLAS too.

### 2. An installed variant is reused when the selection would change (#22758)

`uv run` (and `uv pip install`) keep an existing environment whenever the installed versions satisfy the requirements, in both directions:

```console
$ uv run probe.py                                                     # ordinary wheels
$ uv run --preview-features wheel-variants --index $INDEX probe.py    # still ordinary
$ uv run --preview-features wheel-variants --index $INDEX --reinstall probe.py   # variants
$ uv run probe.py                                                     # still variants, no message
```

The same happens when only `--variants-target` / `UV_VARIANTS_TARGET` changes: an OpenBLAS environment is reused under a v4 + MKL target. #22758 says a compatible installed variant stays preferred even if another ranks higher. That is reasonable for `uv pip`. For script environments, though, the last line means a script with no variant settings keeps running experimental wheels silently. A message would help even if the behaviour stays.

### 3. Built-in x86-64 provider not matched for NumPy

The two packages describe the same provider differently in `variants.json`:

```json
"x86_64": {"plugin-api": "x86_64_variant_provider.plugin:X8664Plugin", "requires": ["x86_64-variant-provider"]}   // numpy
"x86_64": {"requires": ["x86_64-variant-provider"]}                                                             // scipy
```

uv logs `Skipping unsupported wheel variant provider x86_64_variant_provider.plugin:X8664Plugin for namespace x86_64` (and the same for `aarch64`), on both macOS and Linux. I read this as the built-in provider being matched only by the default entry point, so NumPy never gets an `x86_64::level` property from detection. On a v4 machine that would presumably mean SciPy v4 + MKL but NumPy OpenBLAS. We don't have a v4 host to confirm. With a `--variants-target` file both packages get `x8664v4_mkl`, so the target path is fine. Should uv accept the explicit entry point for vendored providers, or should the NumPy metadata drop it?

### 4. `--variants-target` (#23527)

It works with `uv pip install` and `uv run` in 0.13.16 and covers what we needed: choosing OpenBLAS over MKL, and capping the CPU level for a build host. Small notes:
- It's missing from `uv pip install --help` and `uv run --help`.
- Omitting a namespace makes it incompatible, as documented, but that's easy to trip over. A target with only `[blas_lapack] provider = ["mkl", "openblas"]` silently resolves to OpenBLAS, because the MKL wheels also need `x86_64::level`. A debug or hint line naming the unmatched namespace would help.

### 5. Locking error messages

Locking is out of scope for now, but the errors are confusing. `uv lock --script` on a script whose inline metadata points numpy/scipy at the variant index says, on macOS:

```
Because numpy==2.5.4 has only unsupported wheel variants ...
```

and on Linux x86-64, contradicting its own hint:

```
cause: Because numpy==2.5.4 has no wheels with a matching Python version tag (e.g., `cp312`) ...
hint: Wheels are available for `numpy` (v2.5.4) with the following Python ABI tags: `cp312`, `cp313`, `cp314`, `cp315`
```

Saying that locking variant-only releases isn't supported yet would save some head-scratching.

### Smaller points

- The index's `variants.json` uses schema `https://variants-schema.wheelnext.dev/v0.2.0.json` and the wheels' `variant.json` uses `v0.0.3.json`. uv recognises neither, and reports that only at debug level, though both still parse.
- uv doesn't log the detected `x86_64::level`. A debug line with the provider outputs would have made the selections above easier to check.

Happy to rerun any of this on a newer build.
