# uv installs NumPy/SciPy MKL variant wheels without MKL

**Status:** confirmed with uv 0.13.16 on x86-64 Linux, 16 December 2026. Not yet
reported upstream.

## Summary

When uv selects the `x8664v4_mkl` variant of NumPy 2.5.4 or SciPy 1.18.1 from
the WheelNext variant index, it installs the wheels but not MKL. The
installation succeeds. Importing NumPy then fails:

```text
ImportError: ... libmkl_intel_ilp64.so.3: cannot open shared object file: No such file or directory
```

## Cause

The MKL wheels do not bundle MKL. They declare it as a dependency that applies
only to the MKL variant:

```text
Requires-Dist: mkl; "blas_lapack::provider::mkl" in variant_properties
```

uv parses this marker but does not yet evaluate it against the selected wheel,
so the marker is always false
([astral-sh/uv#23374](https://github.com/astral-sh/uv/pull/23374)). As a result,
`mkl` is never installed. "Evaluate variant markers against the selected wheel"
is still unchecked on the
[wheel variants tracker](https://github.com/astral-sh/uv/issues/22043).

| Extension | MKL libraries not found |
|---|---|
| `numpy/linalg/_umath_linalg` | `libmkl_intel_ilp64.so.3`, `libmkl_intel_thread.so.3`, `libmkl_core.so.3`, `libiomp5.so` |
| `scipy/linalg/_flapack` | `libmkl_rt.so.3` |

## Repro

You need x86-64 Linux and uv 0.13.16 or later. An AVX-512 CPU is not needed:
the target file tells uv to assume a v4 CPU with MKL, in place of CPU
detection. The import fails while loading MKL, before any AVX-512 code runs, so
a real v4 machine fails the same way. The script uses a temporary directory and
cache, and changes nothing else.

```sh
#!/usr/bin/env bash
set -u
cd "$(mktemp -d)" && export UV_CACHE_DIR=$PWD/cache
cat > v4-mkl.toml <<'EOF'
[x86_64]
level = ["v4", "v3", "v2", "v1"]

[blas_lapack]
provider = ["mkl", "openblas"]
EOF
uv --version
uv venv -q --python 3.14 .venv
uv pip install --python .venv/bin/python --only-binary :all: \
    --preview-features wheel-variants \
    --default-index https://pypi.org/simple \
    --index https://wheelnext.github.io/variants-index/v0.2.0/ \
    --variants-target v4-mkl.toml \
    numpy==2.5.4 scipy==1.18.1
ls .venv/lib/python3.14/site-packages/*.dist-info/variant.json
ldd .venv/lib/python3.14/site-packages/numpy/linalg/_umath_linalg*.so | grep 'not found'
.venv/bin/python -c 'import numpy' 2>&1 | grep 'Original error'
```

Expected output, trimmed:

```text
uv 0.13.16 (x86_64-unknown-linux-gnu)
Installed 2 packages in ...
 + numpy==2.5.4
 + scipy==1.18.1
.venv/lib/python3.14/site-packages/numpy-2.5.4.dist-info/variant.json
.venv/lib/python3.14/site-packages/scipy-1.18.1.dist-info/variant.json
	libmkl_intel_ilp64.so.3 => not found
	libmkl_intel_thread.so.3 => not found
	libmkl_core.so.3 => not found
	libiomp5.so => not found
Original error was: libmkl_intel_ilp64.so.3: cannot open shared object file: No such file or directory
```

Only two packages are installed, and `mkl` is not one of them. Replacing
`provider = ["mkl", "openblas"]` with `provider = ["openblas"]` selects the
OpenBLAS variant, which imports and works.

## Impact

- Any machine where uv selects the MKL variant gets an environment that cannot
  import NumPy. This needs an AVX-512 CPU (or a target file like the one
  above), and the `wheel-variants` preview.
- Nothing warns at install time. The failure only appears at import.
- The same marker is declared by every NumPy and SciPy variant wheel on the
  index, but it only matters for the MKL ones.

## Possible fixes (for uv)

1. Evaluate variant markers against the selected wheel, which is the tracked
   item. `mkl` is then installed with the MKL variant.
2. Until that lands, skip variants whose dependencies are gated on their own
   properties, or warn when such a variant is selected.

## Workarounds

**Install `mkl` yourself.** PyPI's `mkl` 2026.2.2 provides every missing
library under the same name (`.so.3`). It installs them into the
environment's `lib/` directory, which the extensions already search: their
`RUNPATH` is `$ORIGIN/../../../..`, which from `site-packages/numpy/linalg/`
is `<env>/lib`. No `LD_LIBRARY_PATH` is needed.

```sh
# After the repro above:
uv pip install --python .venv/bin/python 'mkl==2026.*'
ldd .venv/lib/python3.14/site-packages/numpy/linalg/_umath_linalg*.so | grep -c 'not found'   # 0
```

For a `uv run` script, add it to the inline dependencies. It comes from PyPI
even when the variant index is `explicit`:

```toml
dependencies = [
    "numpy==2.5.4",
    "scipy==1.18.1",
    "mkl==2026.*; sys_platform == 'linux' and platform_machine == 'x86_64'",
]
```

Verified on a CPU without AVX-512 (uv 0.13.16, v4 + MKL target): all
libraries resolve, and `LD_DEBUG` shows every MKL library loading and
initializing. Importing NumPy then stops with `Illegal instruction` inside
NumPy's own AVX-512 code. That is expected on this CPU, and it means NumPy
and SciPy could not be run here. A v4 machine is needed to confirm that they
work end to end.

The cost: `mkl` and its dependencies (`intel-openmp`, `tbb`, `umf`, `tcmlib`,
`intel-cmplr-lib-ur`) add about 956 MB to the environment. Neither PEP 508 nor
uv can make a dependency conditional on the selected variant; that is the
bug. So in a script, this dependency is also installed on machines that get
OpenBLAS. Only add it where the MKL variant is expected.

**Avoid MKL.** Prefer OpenBLAS in a target file (`provider = ["openblas"]`),
as above.

## More

- Background and related findings: [uv-feedback.md](uv-feedback.md), finding 4.
- Longer reproducer: [`variants-target.sh`](../experiments/stage0/variants-target.sh),
  with its [transcript](../experiments/stage0/results/uv-0.13.16-variants-target-linux-x86_64.txt).
