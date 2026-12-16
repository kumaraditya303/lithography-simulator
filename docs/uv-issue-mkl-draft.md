<!--
Draft for a new issue on astral-sh/uv, using the "Bug report" template.
Title: Wheel variants: `mkl` is not installed with the MKL variants of numpy and scipy
-->

### Summary

The `x8664v4_mkl` variants of numpy 2.5.4 and scipy 1.18.1 on the WheelNext index don't bundle MKL. Instead they declare it as a variant-conditional dependency:

```
Requires-Dist: mkl; "blas_lapack::provider::mkl" in variant_properties
```

uv doesn't evaluate variant markers yet (#23374), so this marker is always false. When uv selects these variants, it installs numpy and scipy without `mkl` and without any warning, and `import numpy` then fails.

The target file below forces the MKL variant, so this reproduces without an AVX-512 machine:

```toml
# v4-mkl.toml
[x86_64]
level = ["v4", "v3", "v2", "v1"]

[blas_lapack]
provider = ["mkl", "openblas"]
```

```console
$ uv venv --python 3.14
$ uv pip install --preview-features wheel-variants --index https://wheelnext.github.io/variants-index/v0.2.0/ --variants-target v4-mkl.toml numpy==2.5.4 scipy==1.18.1
Resolved 2 packages in 23.75s
Prepared 2 packages in 12.95s
Installed 2 packages in 14ms
 + numpy==2.5.4
 + scipy==1.18.1
$ .venv/bin/python -c 'import numpy'
[...]
ImportError: libmkl_intel_ilp64.so.3: cannot open shared object file: No such file or directory
```

Installing `mkl` explicitly works around it. However, a script can't make that dependency conditional on the selected variant, so machines that get the OpenBLAS variant download ~1 GB of MKL too.

### Platform

Ubuntu 26.04.1 x86_64 (WSL2)

### Version

uv 0.13.16 (x86_64-unknown-linux-gnu)

### Python version

Python 3.14.7
